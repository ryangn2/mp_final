#!/usr/bin/env python3
"""Prediction-only Test diagnostics (no GT): which candidate meshes the final post-processing kept or dropped.

For each Test scene, every candidate mesh of the pre-post-processing scene (`--base`, the baseline plus rescued
objects) is labelled by its fate in the final variant (`--final`): kept or dropped, original or rescued. The report
also records each scene's camera elevation and the tallest candidate's z-range (a tabletop-only table stays near
the top). For the scenes in `--figure`, surface samples of each candidate are projected into the input frame
that shows the dropped meshes best, painted far to near, and saved as one contact sheet.

    python scripts/colab/test_defects.py --figure 019 007 000 013
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from track2_io import load_scene

OUT = ROOT / 'outputs'
COLORS = {'kept': (40, 200, 70), 'dropped': (230, 30, 30), 'rescued kept': (40, 170, 255),
          'rescued dropped': (255, 150, 0)}


def world_points(glb, count=4000):
    """Surface samples in Blender world coordinates (glTF is Y-up: (x, y, z)_gltf -> (x, -z, y))."""
    import trimesh
    mesh = trimesh.load(glb, force='mesh')
    points = trimesh.sample.sample_surface(mesh, count, seed=0)[0]
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], 1)


def fates(scene, base, final):
    manifest = json.loads((OUT / base / scene / 'evaluation/mesh_manifest.json').read_text())['meshes']
    rescued = OUT / 'fire3d_rescue' / scene / 'evaluation/mesh_manifest.json'
    count = len(json.loads(rescued.read_text())['meshes']) if rescued.is_file() else 0
    rescued_ids = set(sorted(m['instance_id'] for m in manifest)[len(manifest) - count:])
    kept = {m['instance_id'] for m in json.loads((OUT / final / scene / 'evaluation/mesh_manifest.json').read_text())['meshes']}
    rows = []
    for m in manifest:
        fate = ('rescued ' if m['instance_id'] in rescued_ids else '') + ('kept' if m['instance_id'] in kept else 'dropped')
        rows.append(dict(id=m['instance_id'], fate=fate, glb=OUT / base / scene / 'evaluation' / m['glb_path']))
    return rows


def elevation(calibration):
    forward = calibration['camera_to_world_cv'][:, :3, 2]  # OpenCV camera looks along +z
    return float(np.degrees(np.median(np.arcsin(-forward[:, 2]))))


def panel(scene, rows, data_root, width=360):
    data = load_scene(data_root, scene)
    calibration = data.calibration
    K = calibration['K']
    clouds = {r['id']: world_points(r['glb']) for r in rows}
    wanted = [r['id'] for r in rows if 'dropped' in r['fate']] or [r['id'] for r in rows]

    def project(points, index):
        inverse = np.linalg.inv(calibration['camera_to_world_cv'][index])
        local = points @ inverse[:3, :3].T + inverse[:3, 3]
        k = K[index] if K.ndim == 3 else K
        z = local[:, 2]
        uv = np.stack([local[:, 0] / z * k[0, 0] + k[0, 2], local[:, 1] / z * k[1, 1] + k[1, 2]], 1)
        w, h = calibration['image_size_wh']
        inside = (z > .05) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return uv[inside], z[inside]

    best = max(range(0, len(data.rgb_paths), 4), key=lambda i: sum(len(project(clouds[o], i)[0]) for o in wanted))
    image = Image.fromarray(data.rgb(best)).convert('RGB')
    overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    order = sorted(rows, key=lambda r: -np.median(project(clouds[r['id']], best)[1]) if len(project(clouds[r['id']], best)[1]) else 0)
    for r in order:
        uv, _ = project(clouds[r['id']], best)
        for u, v in uv:
            draw.ellipse((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill=COLORS[r['fate']] + (150,))
    image = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
    image = image.resize((width, int(width * image.size[1] / image.size[0])))
    return image, best, elevation(calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='base_rescue')
    parser.add_argument('--final', default='t2p_rescue')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/scenes')
    parser.add_argument('--figure', nargs='*', default=[])
    parser.add_argument('--output', type=Path, default=ROOT / 'figures/test_defects.png')
    args = parser.parse_args()
    report = []
    for i in range(20):
        scene = f'test_scene_{i:03d}'
        rows = fates(scene, args.base, args.final)
        calibration = load_scene(args.data_root, scene).calibration
        tallest = max(rows, key=lambda r: np.ptp(world_points(r['glb'], 2000)[:, 2]))
        z = world_points(tallest['glb'], 2000)[:, 2]
        counts = {f: sum(r['fate'] == f for r in rows) for f in COLORS}
        report.append(dict(scene=scene, elevation_deg=round(elevation(calibration), 1),
                           tallest_id=tallest['id'], tallest_z=[round(float(z.min()), 3), round(float(z.max()), 3)],
                           **counts))
        print(json.dumps(report[-1]))
    (OUT / 'diagnostics').mkdir(exist_ok=True)
    (OUT / 'diagnostics/test_defects.json').write_text(json.dumps(report, indent=1) + '\n')
    if not args.figure:
        return
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
    except OSError:
        font = ImageFont.load_default()
    panels = []
    for suffix in args.figure:
        scene = f'test_scene_{suffix}'
        rows = fates(scene, args.base, args.final)
        image, frame, elev = panel(scene, rows, args.data_root)
        tile = Image.new('RGB', (image.size[0], image.size[1] + 22), 'white')
        tile.paste(image, (0, 22))
        ImageDraw.Draw(tile).text((4, 4), f'{scene}, frame {frame}, camera pitch {elev:.0f} deg', fill='black', font=font)
        panels.append(tile)
    columns = 2
    w, h = max(p.size[0] for p in panels), max(p.size[1] for p in panels)
    sheet = Image.new('RGB', (columns * w + 10, math.ceil(len(panels) / columns) * h + 30), 'white')
    for k, p in enumerate(panels):
        sheet.paste(p, ((k % columns) * (w + 10), (k // columns) * h))
    legend = ImageDraw.Draw(sheet)
    x = 4
    for name, color in COLORS.items():
        legend.rectangle((x, sheet.size[1] - 22, x + 14, sheet.size[1] - 8), fill=color)
        legend.text((x + 18, sheet.size[1] - 23), name, fill='black', font=font)
        x += 150
    args.output.parent.mkdir(exist_ok=True)
    sheet.save(args.output)
    print('saved', args.output)


if __name__ == '__main__':
    main()
