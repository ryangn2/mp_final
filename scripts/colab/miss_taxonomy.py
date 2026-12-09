#!/usr/bin/env python3
"""D6: why each Val foreground GT object is unmatched in a final variant (analysis only; GT is never an input).

Classes per unmatched GT object:
  near-miss    some prediction overlaps it at AABB IoU 0.05-0.25; split by the prediction/GT volume ratio into
               group (> 2: the box swallows neighbours), partial (< 0.5) and offset, and by whether that
               prediction is matched to another GT object (taken);
  track only   no such prediction, but a fuse_frac15 track overlaps it at IoU >= 0.05 (dropped later);
  no track     nothing overlaps it. For these, the predicted-depth points inside the GT box (every 8th frame) are
               split into unassigned (instance label 0 in fuse_frac15) and assigned, the ceiling for clustering
               the residual points.

    python scripts/colab/miss_taxonomy.py --algorithm t2p_rescue
"""
import argparse
import base64
import collections
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation.portable_metric import bbox_iou

OUT = ROOT / 'outputs'
REPORT = 'evaluation/reports/evaluation/default'
PERCEPTION = 'intermediates/perception'


def features(path):
    decode = lambda r: np.frombuffer(base64.b64decode(r['data']), '<f8').reshape(r['shape'])
    return {o['id']: decode(o['bounds']) for o in json.loads(path.read_text())['objects']}


def volume(bounds):
    return float(np.prod(np.maximum(bounds[1] - bounds[0], 1e-6)))


def best(bounds, candidates):
    scored = [(bbox_iou(bounds, b), key) for key, b in candidates.items()]
    return max(scored, key=lambda s: s[0]) if scored else (0.0, None)


def residual_points(scene, bounds, step):
    """Predicted-depth points inside a GT box, split by fuse_frac15 instance label, plus the frames that see some."""
    rgbd = OUT / 'geom_val' / scene / PERCEPTION / 'rgbd'
    instances = OUT / 'fuse_frac15' / scene / PERCEPTION / 'instances'
    unassigned, assigned, frames, owners = 0, 0, 0, collections.Counter()
    for path in sorted(rgbd.glob('frame_*.npz'))[::step]:
        data = np.load(path)
        depth, valid, K = data['depth'], data['valid'].astype(bool), data['K']
        v, u = np.nonzero(valid & (depth > 0))
        z = depth[v, u]
        local = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        world = local @ data['camera_to_world_cv'][:3, :3].T + data['camera_to_world_cv'][:3, 3]
        inside = np.all((world >= bounds[0]) & (world <= bounds[1]), 1)
        if not inside.any():
            continue
        frames += 1
        labels = np.asarray(Image.open(instances / f'{path.stem}.png'), np.int32)[v[inside], u[inside]]
        unassigned += int(np.sum(labels == 0))
        assigned += int(np.sum(labels > 0))
        owners.update(labels[labels > 0].tolist())
    return dict(unassigned=unassigned, assigned=assigned, frames_with_points=frames,
                main_owner=owners.most_common(1)[0] if owners else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', default='t2p_rescue')
    parser.add_argument('--gt-reports', default='t2p_final3', help='Any evaluated algorithm; GT boxes are shared')
    parser.add_argument('--step', type=int, default=8, help='Every n-th frame for the residual-point count')
    args = parser.parse_args()
    rows, totals = [], collections.Counter()
    for scene in [f'val_scene_{i:03d}' for i in range(10)]:
        report = OUT / args.algorithm / scene / REPORT
        gt = features(OUT / args.gt_reports / scene / REPORT / 'gt_renders/features_v3/features.json')
        pred = features(report / 'pred_renders/features_v3/features.json')
        pairs = json.loads((report / 'metrics.json').read_text())['matching']['pairs']
        matched_gt, owner_of = {g for g, _ in pairs}, {p: g for g, p in pairs}
        tracks = {o['object_id']: np.asarray(o['bbox_world'], float) for o in json.loads(
            (OUT / 'fuse_frac15' / scene / PERCEPTION / 'objects.json').read_text())['objects']}
        for gid, bounds in sorted(gt.items()):
            if gid == 1 or gid in matched_gt:
                continue
            row = dict(scene=scene, gt=gid, extent_m=round(float((bounds[1] - bounds[0]).max()), 3))
            iou, pid = best(bounds, pred)
            if iou >= .05:
                ratio = volume(pred[pid]) / volume(bounds)
                shape = 'group' if ratio > 2 else 'partial' if ratio < .5 else 'offset'
                taken = pid in owner_of
                row.update(kind=f'near-miss/{shape}' + ('/taken' if taken else ''), iou=round(iou, 3), pred=pid,
                           volume_ratio=round(ratio, 2), pred_matched_to=owner_of.get(pid))
            else:
                track_iou, track = best(bounds, tracks)
                if track_iou >= .05:
                    row.update(kind='track only', iou=round(track_iou, 3), track=track)
                else:
                    row.update(kind='no track', **residual_points(scene, bounds, args.step))
            totals[row['kind']] += 1
            rows.append(row)
            print(json.dumps(row, default=str))
    total_points = [r for r in rows if r['kind'] == 'no track']
    print('TOTALS', dict(totals), 'unmatched', len(rows))
    print('no-track objects with >= 200 unassigned points (every %d-th frame): %d of %d' % (
        args.step, sum(r['unassigned'] >= 200 for r in total_points), len(total_points)))
    (OUT / 'diagnostics').mkdir(exist_ok=True)
    (OUT / 'diagnostics' / f'd6_miss_taxonomy_{args.algorithm}.json').write_text(
        json.dumps(dict(rows=rows, totals=totals), indent=1, default=str) + '\n')


if __name__ == '__main__':
    main()
