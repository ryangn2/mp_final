"""D4: why matched foreground predictions are not collision-free (Val), per variant.

Categories per matched, non-free prediction: table contact (every colliding partner is a support/table prediction),
object-object (some partner is another object; split by whether that partner is matched or an FP), and
floor/invalid (no colliding pair: below the floor or an incomplete collision solid).
"""
import collections
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / 'outputs'


def find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


for alg in sys.argv[1:] or ['t2p_final3', 't2p_rescue']:
    totals = collections.Counter()
    print(f'\n== {alg}')
    for i in range(10):
        scene = f'val_scene_{i:03d}'
        metrics = json.loads((OUT / alg / scene / 'evaluation/reports/evaluation/default/metrics.json').read_text())
        matching, collision = find(metrics, 'matching'), find(metrics, 'collision')
        foreground = {p for _, p in matching['foreground_pairs']}
        support = {p for _, p in matching['pairs']} - foreground
        partners = collections.defaultdict(set)
        for pair in collision['collisions']:
            partners[pair['first']].add(pair['second'])
            partners[pair['second']].add(pair['first'])
        rows = []
        for p in sorted(foreground):
            if p not in collision['nonfree_ids']:
                kind = 'free'
            elif not partners[p]:
                kind = 'floor/invalid'
            elif partners[p] <= support:
                kind = 'table'
            elif partners[p] - support <= foreground:
                kind = 'object(matched)'
            else:
                kind = 'object(FP)'
            totals[kind] += 1
            rows.append(f'{p}:{kind}')
        group = find(metrics, 'collision_free')
        print(f"{scene[-3:]} support_complete={matching['support_complete']} collision={group}  " + '  '.join(rows))
    print('TOTALS', dict(totals))
