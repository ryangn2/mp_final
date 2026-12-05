#!/usr/bin/env python3
"""Proxy matching for perception variants: fused-point AABBs vs GT boxes, scored by the evaluator's match_instances.

Matching uses only AABB IoU and Fire3D places each mesh inside its observed-points box, so fusion variants can be
compared without Fire3D. GT boxes come from a previous evaluation's gt_renders features (Val/Dev only).

    python scripts/colab/proxy_matching.py --predictions outputs/percep_v2_keep --gt-reports outputs/baseline
"""
import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation.portable_metric import match_instances

REPORT = 'evaluation/reports/evaluation/default'


def decode(record):
    return np.frombuffer(base64.b64decode(record['data']), '<f8').reshape(record['shape'])


def score(objects, gt):
    pred = [dict(id=o['object_id'], bounds=np.asarray(o['bbox_world'], float)) for o in objects]
    result = match_instances(gt, pred, {1})
    return {k: result[k] for k in ('tp', 'fp', 'fn', 'gt_objects', 'instance_f1', 'recall', 'support_complete')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='Algorithm folder with perception runs')
    parser.add_argument('--gt-reports', type=Path, required=True, help='Algorithm folder with evaluated reports')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rows = []
    for run in sorted(args.predictions.glob('*_scene_*/intermediates/perception/objects.json')):
        scene = run.parts[-4]
        features = args.gt_reports / scene / REPORT / 'gt_renders/features_v3/features.json'
        if not features.is_file():
            continue
        gt = [dict(id=o['id'], bounds=decode(o['bounds'])) for o in json.loads(features.read_text())['objects']]
        rows.append(dict(scene=scene, **score(json.loads(run.read_text())['objects'], gt)))
    total = {k: sum(r[k] for r in rows) for k in ('tp', 'fp', 'fn', 'gt_objects')}
    total.update(scenes=len(rows), mean_f1=float(np.mean([r['instance_f1'] for r in rows])) if rows else 0.0,
                 tables=sum(r['support_complete'] for r in rows))
    for r in rows:
        print(r['scene'], r['tp'], r['fp'], r['fn'], round(r['instance_f1'], 3), r['support_complete'])
    print(json.dumps(total))
    if args.output:
        args.output.write_text(json.dumps({'scenes': rows, 'total': total}, indent=2) + '\n')


if __name__ == '__main__':
    main()
