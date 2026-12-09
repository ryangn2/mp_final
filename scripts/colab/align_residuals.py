"""D3: observed fused points -> mesh residuals per Val object, and the translation a trimmed ICP would apply.

For each non-table object in the base_rescue GLBs (baseline + rescued, before post-processing) and in the t2p_rescue output (after
placement), sample the mesh surface densely, query each observed point's nearest mesh point, and run a few
translation-only trimmed-ICP steps (80th-percentile trim, 2 cm max correspondence). Prints per-object
median/p80 residuals before and after, the xy/z translation, and the inlier fraction.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from baselines.mesh_output import load_textured_meshes  # noqa: E402

OUT = ROOT / 'outputs'
rng = np.random.default_rng(0)


def residuals(points, tree, offset):
    d, idx = tree.query(points + offset, k=1)
    return d, idx


def icp_translation(points, surface, iterations=15, trim=80, max_d=.02):
    tree = cKDTree(surface)
    offset = np.zeros(3)
    d0, _ = residuals(points, tree, offset)
    for _ in range(iterations):
        d, idx = residuals(points, tree, offset)
        keep = (d <= np.percentile(d, trim)) & (d <= max_d)
        if keep.sum() < 50:
            break
        step = (surface[idx[keep]] - (points[keep] + offset)).mean(0)
        offset += step
        if np.linalg.norm(step) < 1e-4:
            break
    d1, _ = residuals(points, tree, offset)
    return d0, d1, offset, float(np.mean(d1 <= max_d))


def analyse(alg, scene, objects_dir, table_id):
    rows = []
    for entry, mesh in load_textured_meshes(OUT / alg / scene / 'evaluation/mesh_manifest.json'):
        ident = entry['instance_id']
        path = objects_dir / f'obj_{ident:03d}/points.npz'
        if ident == table_id or not path.is_file():
            continue
        points = np.load(path)['xyz'].astype(np.float64)
        if len(points) > 4000:
            points = points[rng.choice(len(points), 4000, replace=False)]
        surface = np.asarray(mesh.sample(200000))
        d0, d1, offset, inliers = icp_translation(points, surface)
        rows.append(dict(scene=scene, id=ident, extent=np.round(mesh.extents, 3).tolist(),
                         med0=np.median(d0) * 1e3, p80_0=np.percentile(d0, 80) * 1e3,
                         med1=np.median(d1) * 1e3, p80_1=np.percentile(d1, 80) * 1e3,
                         dxy=np.linalg.norm(offset[:2]) * 1e3, dz=offset[2] * 1e3, inliers=inliers))
    return rows


def table_of(scene):
    report = json.loads((OUT / 't2p_rescue/reports' / f'{scene}.json').read_text())
    return report.get('table_completion', {}).get('table_id')


summary = {}
for alg in ['base_rescue', 't2p_rescue']:
    rows = []
    for i in range(10):
        scene = f'val_scene_{i:03d}'
        rows += analyse(alg, scene, OUT / 'base_rescue' / scene / 'intermediates/perception/objects', table_of(scene))
    print(f'\n== {alg}: {len(rows)} objects (residuals in mm)')
    for r in rows:
        print(f"{r['scene'][-3:]} obj {r['id']:3d} ext {r['extent']}  med {r['med0']:5.1f} p80 {r['p80_0']:5.1f}"
              f"  -> med {r['med1']:5.1f} p80 {r['p80_1']:5.1f}  dxy {r['dxy']:5.1f} dz {r['dz']:+6.1f}"
              f"  inl {r['inliers']:.2f}")
    keys = ['med0', 'p80_0', 'med1', 'p80_1', 'dxy', 'dz']
    summary[alg] = {k: float(np.median([r[k] for r in rows])) for k in keys}
    summary[alg]['frac_dxy_over_5mm'] = float(np.mean([r['dxy'] > 5 for r in rows]))
    summary[alg]['frac_p80_gain_over_20pct'] = float(np.mean([r['p80_1'] < .8 * r['p80_0'] for r in rows]))
    print('MEDIANS', json.dumps(summary[alg], indent=None))
(OUT / 'diagnostics').mkdir(exist_ok=True)
(OUT / 'diagnostics/align_residuals.json').write_text(json.dumps(summary, indent=2))
