"""E2 prototype: held-out geometric support of the rescued Val tracks, with thresholds fixed beforehand on others.

Objects come from fuse_frac15 (fused points + observed_frames). Non-table tracks seen in >= 48 frames and smaller
than 0.3 m are the calibration positives; tracks seen in < 48 frames are the rescued candidates. For each object,
every 2nd frame in which it has NO associated detection is held out: project its fused points, keep the nearest
point per 2-pixel cell (self-occlusion), and compare with the predicted depth there (geom_val RGB-D):
  confirmed |z - d| < tol;  occluded d < z - tol;  violated d > z + tol (seen through).
A frame is visible if confirmed + violated >= 50% of the in-view points, supporting if confirmed / (confirmed +
violated) >= 0.7; the support ratio is supporting / visible frames.
Calibration uses the positives only, before any candidate is scored: the confidence floor is the lowest decile
whose median near-surface residual is within 1.5x the best decile, tol is the 90th percentile of the confident
near-surface residuals, and rho is the 10th percentile of the positives' support ratios.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'outputs'
FUSE, DEPTH = 'fuse_frac15', 'geom_val'
DEFAULT_MIN = 48
rng = np.random.default_rng(0)


def load_frames(scene):
    frames = {}
    for path in sorted((OUT / DEPTH / scene / 'intermediates/perception/rgbd').glob('frame_*.npz'))[::2]:
        data = np.load(path)
        frames[int(path.stem.split('_')[1])] = dict(
            K=data['K'], inverse=np.linalg.inv(data['camera_to_world_cv']), depth=data['depth'].astype(np.float32),
            confidence=data['confidence'].astype(np.float32), valid=data['valid'].astype(bool))
    return frames


def residuals(points, frame):
    """Signed z - d and depth confidence for self-unoccluded in-view points with valid depth; in-view count."""
    local = points @ frame['inverse'][:3, :3].T + frame['inverse'][:3, 3]
    local = local[local[:, 2] > .05]
    z = local[:, 2]
    u = np.floor(local[:, 0] / z * frame['K'][0, 0] + frame['K'][0, 2]).astype(int)
    v = np.floor(local[:, 1] / z * frame['K'][1, 1] + frame['K'][1, 2]).astype(int)
    h, w = frame['depth'].shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[inside], v[inside], z[inside]
    if not len(z):
        return np.empty(0), np.empty(0), 0
    cell = (v // 2) * w + (u // 2)
    nearest = np.full(cell.max() + 1, np.inf)
    np.minimum.at(nearest, cell, z)
    front = z <= nearest[cell] + .01
    u, v, z = u[front], v[front], z[front]
    usable = frame['valid'][v, u] & (frame['depth'][v, u] > 0)
    u, v = u[usable], v[usable]
    return z[usable] - frame['depth'][v, u], frame['confidence'][v, u], int(front.sum())


def support(points, frames, detected, tol, confidence_floor):
    visible = supporting = violated_frames = 0
    for index, frame in frames.items():
        if index in detected:
            continue
        r, confidence, in_view = residuals(points, frame)
        if in_view < 20:
            continue
        r = r[confidence >= confidence_floor]
        confirmed, violated = int(np.sum(np.abs(r) < tol)), int(np.sum(r < -tol))
        if confirmed + violated >= .5 * in_view:
            visible += 1
            supporting += confirmed / max(confirmed + violated, 1) >= .7
            violated_frames += violated > confirmed
    return dict(visible=visible, supporting=int(supporting), violated_frames=violated_frames,
                ratio=supporting / visible if visible else float('nan'))


def objects(scene):
    listing = json.loads((OUT / FUSE / scene / 'intermediates/perception/objects.json').read_text())['objects']
    for o in listing:
        xyz = np.load(OUT / FUSE / scene / f"intermediates/perception/objects/obj_{o['object_id']:03d}/points.npz")['xyz']
        if len(xyz) > 3000:
            xyz = xyz[rng.choice(len(xyz), 3000, replace=False)]
        bbox = np.asarray(o['bbox_world'])
        yield o, xyz.astype(np.float64), bbox[1] - bbox[0]


def is_positive(o, extent):
    return len(o['observed_frames']) >= DEFAULT_MIN and extent.max() < .3


scenes = [f'val_scene_{i:03d}' for i in range(10)]
frames = {scene: load_frames(scene) for scene in scenes}

# 1) Calibration from the positives' held-out residuals (every 4th held-out frame), before any candidate is seen.
pooled = []
for scene in scenes:
    for o, xyz, extent in objects(scene):
        if not is_positive(o, extent):
            continue
        for index, frame in list(frames[scene].items())[::2]:
            if index not in o['observed_frames']:
                r, confidence, _ = residuals(xyz, frame)
                pooled.append(np.stack([confidence, np.abs(r)], 1))
pooled = np.concatenate(pooled)
near = pooled[pooled[:, 1] < .05]
edges = np.quantile(near[:, 0], np.linspace(0, 1, 11))
medians = [float(np.median(near[(near[:, 0] >= a) & (near[:, 0] <= b), 1])) for a, b in zip(edges[:-1], edges[1:])]
confidence_floor = float(next(a for a, m in zip(edges[:-1], medians) if m <= 1.5 * min(medians)))
tol = float(np.percentile(near[near[:, 0] >= confidence_floor, 1], 90))
print('confidence deciles', np.round(edges, 3).tolist())
print('median near-surface |r| per decile (mm)', [round(m * 1e3, 1) for m in medians])
print(f'confidence floor {confidence_floor:.3f}, tol {tol * 1e3:.1f} mm ({len(pooled)} residuals, {len(near)} near)')

# 2) Support ratios: positives fix rho, then the candidates are scored with all thresholds fixed.
positives, candidates = [], []
for scene in scenes:
    for o, xyz, extent in objects(scene):
        rescued = len(o['observed_frames']) < DEFAULT_MIN
        if not (rescued or is_positive(o, extent)):
            continue
        row = dict(scene=scene, object_id=o['object_id'], family=o.get('family'), frames=len(o['observed_frames']),
                   extent=np.round(extent, 3).tolist(),
                   **support(xyz, frames[scene], set(o['observed_frames']), tol, confidence_floor))
        (candidates if rescued else positives).append(row)
ratios = np.array([p['ratio'] for p in positives if p['visible'] >= 24])
rho = float(np.percentile(ratios, 10))
print(f'positives {len(positives)} ({len(ratios)} with >= 24 visible held-out frames): ratio p10 {rho:.3f}, '
      f'median {np.median(ratios):.3f}, min {ratios.min():.3f}')
print('\nRESCUED CANDIDATES (seen in < 48 frames)')
for c in candidates:
    keep = c['visible'] >= 24 and c['ratio'] >= rho
    print(f"{c['scene'][-3:]} obj {c['object_id']:3d} {c['family']!s:10s} frames {c['frames']:2d} ext {c['extent']} "
          f"visible {c['visible']:3d} supporting {c['supporting']:3d} violated {c['violated_frames']:3d} "
          f"ratio {c['ratio']:.2f} -> {'KEEP' if keep else 'REJECT'}")
(OUT / 'diagnostics').mkdir(exist_ok=True)
(OUT / 'diagnostics/held_out_support.json').write_text(json.dumps(dict(
    tol_m=tol, confidence_floor=confidence_floor, rho=rho, confidence_deciles=edges.tolist(),
    median_near_residual_per_decile=medians, positives=positives, candidates=candidates), indent=1, default=float))
