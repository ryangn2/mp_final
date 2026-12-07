#!/usr/bin/env python3
"""Prediction-only audit of the collision records a submission carries, per scene. Read-only.

Reads either a Kaggle CSV (what was actually uploaded) or evaluated Val/Dev predictions (the same records,
from each scene's pred_renders/features_v3). For every scene it reports object statuses and voxel-run counts, the
table candidate's z-range, and the evaluator's collision_free split into floor / invalid / table / object-object
causes, using an assumed floor (GT floor_z is private on Test). Evaluated scenes also print the official groups.

    python scripts/colab/audit_csv.py --csv outputs/kaggle/t2p_final_test.csv \
        --cache outputs/kaggle/t2p_final_test_cache --reports outputs/t2p_final/reports
    python scripts/colab/audit_csv.py --predictions outputs/t2p_final --split val --reports outputs/t2p_final/reports
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation.portable_metric import (PROTOCOL, collision_free, decode_payload, payloads_from_frame, read_array,
                                        read_runs, validate_record)

REPORT = 'evaluation/reports/evaluation/default'


def parse_features(objects):
    """features.json objects -> the rows collision_free expects (no views needed)."""
    return [dict(id=o['id'], bounds=read_array(o['bounds'], '<f8', 2),
                 collision=dict(status=o['collision']['status'], occupied=read_runs(o['collision']['occupied']),
                                core=read_runs(o['collision']['core']))) for o in objects]


def csv_scenes(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for identity, payload in payloads_from_frame(frame, 'Id'):
        yield identity, validate_record(decode_payload(payload), identity), None


def evaluated_scenes(root, split):
    for scene in sorted(root.glob(f'{split}_scene_*')):
        features = scene / REPORT / 'pred_renders/features_v3/features.json'
        if not features.is_file():
            continue
        metrics = scene / REPORT / 'metrics.json'
        yield scene.name, parse_features(json.loads(features.read_text())['objects']), \
            json.loads(metrics.read_text()) if metrics.is_file() else None


def table_candidate(rows, min_extent=0.6):
    """Same rule as support.find_table without labels: the widest object by its smaller xy extent."""
    width = {r['id']: float(np.min(r['bounds'][1, :2] - r['bounds'][0, :2])) for r in rows}
    wide = [i for i, w in width.items() if w >= min_extent]
    return max(wide, key=width.get) if wide else None


def audit(identity, rows, floor_z, table):
    by_id = {r['id']: r for r in rows}
    check = collision_free(rows, floor_z)
    tol = PROTOCOL['collision']['tolerance_m']
    floor = {r['id'] for r in rows if r['bounds'][0, 2] < floor_z - tol}
    invalid = {r['id'] for r in rows if r['collision']['status'] != 'complete'}
    table_pairs = [p for p in check['collisions'] if table in (p['first'], p['second'])]
    object_pairs = [p for p in check['collisions'] if table not in (p['first'], p['second'])]
    others = [i for i in by_id if i != table]
    runs = [len(r['collision']['occupied']) + len(r['collision']['core']) for r in rows]
    return dict(
        scene=identity, objects=len(rows), statuses=dict(Counter(r['collision']['status'] for r in rows)),
        runs_total=int(sum(runs)), runs_max=int(max(runs, default=0)), table_id=table,
        table_z=[round(float(v), 3) for v in by_id[table]['bounds'][:, 2]] if table is not None else None,
        floor_ids=sorted(floor - ({table} if table is not None else set())), invalid_ids=sorted(invalid),
        table_pairs=len(table_pairs), object_pairs=len(object_pairs),
        free_others=sum(i not in check['nonfree_ids'] for i in others), others=len(others))


def report_fields(reports, identity):
    path = reports / f'{identity}.json' if reports else None
    if path is None or not path.is_file():
        return {}
    report = json.loads(path.read_text())
    table = report.get('table_completion', {})
    placement = report.get('placement', {})
    return dict(r_table=table.get('table_id'), action=table.get('action'), slab=table.get('slab'),
                floor_est=table.get('floor_estimate_m'), floor_rejected=table.get('floor_rejected_m'),
                drop=placement.get('table_level', {}).get('drop_from_top_m'),
                r_nonfree=len(placement.get('final', {}).get('nonfree_ids', [])),
                repaired=report.get('repaired_components'))


def receipt_fields(cache, identity):
    path = cache / identity / 'features_v3/receipt.json' if cache else None
    if path is None or not path.is_file():
        return {}
    receipt = json.loads(path.read_text())
    return dict(voxel_seconds=round(receipt['wall_seconds'], 1),
                receipt_statuses=dict(Counter(d['status'] for d in receipt['collision_diagnostics'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--csv', type=Path)
    source.add_argument('--predictions', type=Path, help='Algorithm folder with evaluated scenes')
    parser.add_argument('--split', default='val')
    parser.add_argument('--floor', type=float, default=-0.006, help='Assumed GT floor_z (Val: -0.006 everywhere)')
    parser.add_argument('--reports', type=Path, help='track2_plus per-scene reports folder')
    parser.add_argument('--cache', type=Path, help='<csv stem>_cache folder with per-scene voxel receipts')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    scenes = csv_scenes(args.csv) if args.csv else evaluated_scenes(args.predictions, args.split)
    rows = []
    for identity, records, metrics in scenes:
        row = audit(identity, records, args.floor, table_candidate(records))
        row.update(report_fields(args.reports, identity))
        row.update(receipt_fields(args.cache, identity))
        if metrics:
            groups, matching = metrics['groups'], metrics['matching']
            row.update(score=round(metrics['final_score'], 2), C=round(groups['collision_free'], 3),
                       recall=round(matching['recall'], 3), tp=matching['tp'], fp=matching['fp'],
                       gt=matching['gt_objects'], support=matching['support_complete'])
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    total = dict(scenes=len(rows), objects=sum(r['objects'] for r in rows),
                 not_complete=sum(sum(n for s, n in r['statuses'].items() if s != 'complete') for r in rows),
                 scenes_not_ready=[r['scene'] for r in rows if set(r['statuses']) != {'complete'}],
                 no_table=[r['scene'] for r in rows if r['table_id'] is None],
                 table_pairs=sum(r['table_pairs'] for r in rows), object_pairs=sum(r['object_pairs'] for r in rows),
                 free_others=sum(r['free_others'] for r in rows), others=sum(r['others'] for r in rows))
    print('TOTAL', json.dumps(total))
    if args.output:
        args.output.write_text(json.dumps(dict(scenes=rows, total=total), indent=2, default=str) + '\n')


if __name__ == '__main__':
    main()
