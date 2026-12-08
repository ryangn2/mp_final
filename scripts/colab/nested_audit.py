#!/usr/bin/env python3
"""Census of nested colliding prediction pairs, and what drop_nested would do with them. Read-only diagnostic.

Runs on predictions *before* drop_nested (t2p_final2). Every colliding non-table pair gets the rule's features
(AABB containment of the smaller box, volume ratio), the victim the rule would pick, both members' predicted
categories and, on evaluated Val/Dev scenes, whether each member is matched to GT. A matched victim whose partner is
unmatched but overlaps the victim's GT box at the matching IoU is a duplicate: the partner takes the match over, so
the drop costs nothing. On Test (Kaggle CSV) the match status is unknown; the census then records whether dropping
the victim frees the kept prediction.
With --sweep it re-applies the rule over a grid of (min_contain, group_max_ratio) and counts drops of unmatched
predictions (correct) vs matched ones (wrong) per split.

    python scripts/colab/nested_audit.py --predictions outputs/t2p_final2 --split val dev --sweep \
        --output outputs/nested_audit/valdev.json --plot outputs/nested_audit/valdev.png
    python scripts/colab/nested_audit.py --csv outputs/kaggle/t2p_final2_test.csv --predictions outputs/t2p_final2 \
        --split test --output outputs/nested_audit/test.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_csv import REPORT, csv_scenes, evaluated_scenes, parse_features, table_candidate
from evaluation.portable_metric import PROTOCOL, bbox_iou, collision_free
from methods.track2_plus.nested import box_volume


def categories(predictions, identity):
    manifest = predictions / identity / 'evaluation/mesh_manifest.json'
    if not manifest.is_file():
        return {}
    return {e['instance_id']: e.get('category') for e in json.loads(manifest.read_text())['meshes']}


def table_id(predictions, identity, rows):
    report = predictions / 'reports' / f'{identity}.json'
    if report.is_file():
        table = json.loads(report.read_text()).get('table_completion', {}).get('table_id')
        if table is not None:
            return table
    return table_candidate(rows)


def gt_bounds(predictions, identity):
    features = predictions / identity / REPORT / 'gt_renders/features_v3/features.json'
    if not features.is_file():
        return {}
    return {r['id']: r['bounds'] for r in parse_features(json.loads(features.read_text())['objects'])}


def truth(p, matched, bounds, gt):
    """What the pair really is: two distinct GT objects, a duplicate of one, or an FP next to a TP."""
    big, small = matched.get(p['big']), matched.get(p['small'])
    if big is not None and small is not None:
        return 'both TP'
    if big is None and small is None:
        return 'both FP'
    hit, other = (p['big'], p['small']) if big is not None else (p['small'], p['big'])
    if bbox_iou(gt[matched[hit]], bounds[other]) >= PROTOCOL['matching_iou']:
        return 'duplicate'
    return 'small FP' if big is not None else 'big FP'


def nested_pairs(rows, table):
    """Colliding non-table pairs with the same features drop_nested computes."""
    bounds = {r['id']: r['bounds'] for r in rows}
    pairs = []
    for pair in collision_free(rows, -np.inf)['collisions']:
        a, b = pair['first'], pair['second']
        if table in (a, b):
            continue
        big, small = sorted((a, b), key=lambda i: -box_volume(bounds[i]))
        overlap = np.clip(np.minimum(bounds[a][1], bounds[b][1]) - np.maximum(bounds[a][0], bounds[b][0]), 0, None)
        contain = float(np.prod(overlap)) / max(box_volume(bounds[small]), 1e-12)
        ratio = box_volume(bounds[big]) / max(box_volume(bounds[small]), 1e-12)
        pairs.append(dict(big=big, small=small, contain=round(contain, 3), ratio=round(ratio, 2)))
    return pairs


def apply_rule(pairs, min_contain, group_max_ratio):
    """drop_nested's greedy pass: most-contained pair first, one drop per pair, skip pairs already touched."""
    dropped = {}
    for p in sorted(pairs, key=lambda p: -p['contain']):
        if p['contain'] < min_contain or p['big'] in dropped or p['small'] in dropped:
            continue
        victim = p['small'] if p['ratio'] > group_max_ratio else p['big']
        dropped[victim] = p['big'] if victim == p['small'] else p['small']
    return dropped


def frees(rows, victim, kept):
    """Whether removing the victim alone leaves the kept prediction collision-free (object-object only)."""
    check = collision_free([r for r in rows if r['id'] != victim], -np.inf)
    return kept not in check['nonfree_ids']


def census(scenes, predictions, split, min_contain, group_max_ratio):
    out = []
    for identity, rows, metrics in scenes:
        table = table_id(predictions, identity, rows)
        names = categories(predictions, identity)
        matched = {p: g for g, p in metrics['matching']['pairs']} if metrics else None
        gt = gt_bounds(predictions, identity)
        bounds = {r['id']: r['bounds'] for r in rows}
        pairs = nested_pairs(rows, table)
        dropped = apply_rule(pairs, min_contain, group_max_ratio)
        for p in pairs:
            victim = next((v for v in (p['big'], p['small']) if v in dropped and dropped[v] in (p['big'], p['small'])),
                          None)
            row = dict(split=split, scene=identity, table=table, **p,
                       big_category=names.get(p['big']), small_category=names.get(p['small']), victim=victim)
            if victim is not None:
                kept = p['small'] if victim == p['big'] else p['big']
                row['frees_kept'] = frees(rows, victim, kept)
            if matched is not None:
                row.update(big_gt=matched.get(p['big']), small_gt=matched.get(p['small']))
                row['truth'] = truth(p, matched, bounds, gt)
                if victim is not None:
                    row['outcome'] = 'correct' if correct(row, victim) else 'wrong (loses a TP)'
            out.append(row)
            print(json.dumps(row), flush=True)
    return out


def correct(row, victim):
    """Dropping the victim loses no match: it is unmatched, or the pair is a duplicate of one GT object."""
    gt = row['big_gt'] if victim == row['big'] else row['small_gt']
    return gt is None or row['truth'] == 'duplicate'


def sweep(rows):
    """Per split: drops of unmatched (correct) vs matched (wrong) predictions over a threshold grid."""
    result = []
    for min_contain in (0.5, 0.6, 0.7, 0.8, 0.9):
        for ratio in (1.5, 2, 3, 4, 6, 8, 12, 16, 32, np.inf):
            cell = dict(min_contain=min_contain, group_max_ratio=ratio if np.isfinite(ratio) else 'inf')
            for split in sorted({r['split'] for r in rows}):
                good = bad = 0
                for scene in sorted({r['scene'] for r in rows if r['split'] == split}):
                    pairs = [r for r in rows if r['scene'] == scene]
                    for victim, kept in apply_rule(pairs, min_contain, ratio).items():
                        row = next(r for r in pairs if {r['big'], r['small']} == {victim, kept})
                        good += correct(row, victim)
                        bad += not correct(row, victim)
                cell[split] = f'{good}/{bad}'
            result.append(cell)
    return result


def plot(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'big FP': ('#2a78c2', 'larger box is an FP (group)'), 'small FP': ('#e08a1e', 'smaller box is an FP'),
              'both FP': ('#8a8a8a', 'both FP'), 'duplicate': ('#3a9e5c', 'duplicates of one GT object'),
              'both TP': ('#c8312b', 'two distinct GT objects')}
    markers = {'val': 'o', 'dev': 's'}
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for split, marker in markers.items():
        for truth, (color, label) in colors.items():
            pts = [(r['ratio'], r['contain']) for r in rows if r['split'] == split and r.get('truth') == truth]
            if pts:
                x, y = zip(*pts)
                ax.scatter(x, y, c=color, marker=marker, s=40, edgecolors='black', linewidths=0.4,
                           label=f'{split.capitalize()}: {label}')
    for r in rows:
        if r.get('outcome', '').startswith('wrong'):
            ax.annotate(f"{r['scene'].replace('_scene_', ' ')}: dropped a TP", (r['ratio'], r['contain']),
                        xytext=(6, -10) if r['ratio'] < 8 else (-6, -12), ha='left' if r['ratio'] < 8 else 'right',
                        textcoords='offset points', fontsize=7)
    ax.axhline(0.5, color='black', lw=0.8, ls='--')
    ax.axvline(8, color='black', lw=0.8, ls=':')
    ax.text(1.05, 0.52, 'rule drops the larger box', fontsize=7, va='bottom')
    ax.text(8.6, 0.52, 'drops the smaller', fontsize=7, va='bottom')
    ax.set_xscale('log')
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax.set_xticks([], minor=True)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(1, max(20, 1.3 * max(r['ratio'] for r in rows)))
    ax.set_ylim(0.2, 1.05)
    ax.set_xlabel('AABB volume ratio (larger / smaller)')
    ax.set_ylabel('containment of the smaller box')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='Algorithm folder before drop_nested')
    parser.add_argument('--csv', type=Path, help='Kaggle CSV for the Test split (no GT)')
    parser.add_argument('--split', nargs='+', default=['val'])
    parser.add_argument('--min-contain', type=float, default=0.5)
    parser.add_argument('--group-max-ratio', type=float, default=8)
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    rows = []
    for split in args.split:
        scenes = csv_scenes(args.csv) if args.csv else evaluated_scenes(args.predictions, split)
        rows += census(scenes, args.predictions, split, args.min_contain, args.group_max_ratio)
    result = dict(pairs=rows)
    if args.sweep:
        result['sweep'] = sweep(rows)
        for cell in result['sweep']:
            print('SWEEP', json.dumps(cell))
    if args.plot:
        plot(rows, args.plot)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + '\n')


if __name__ == '__main__':
    main()
