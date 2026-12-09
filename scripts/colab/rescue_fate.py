"""D0: fate of every object t2p_rescue added on Val (matched / dropped by which rule / left unmatched)."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'outputs'
SCENES = [f'val_scene_{i:03d}' for i in range(10)]


def manifest_ids(alg, scene):
    path = OUT / alg / scene / 'evaluation/mesh_manifest.json'
    return {e['instance_id']: e for e in json.loads(path.read_text())['meshes']}


def metrics(alg, scene):
    return json.loads((OUT / alg / scene / 'evaluation/reports/evaluation/default/metrics.json').read_text())


def find(obj, key):
    """First nested dict value under key."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def mentions(obj, ident, path=''):
    """Report paths whose key or scalar/list value names this instance id."""
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'config':
                continue
            if str(k) == str(ident):
                hits.append(f'{path}/{k}={json.dumps(v, default=str)[:120]}')
            hits += mentions(v, ident, f'{path}/{k}')
    elif isinstance(obj, list):
        if any(x == ident for x in obj if isinstance(x, int)):
            hits.append(f'{path}: in list')
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                hits += mentions(v, ident, f'{path}[{i}]')
    return hits


def source_object(scene, ident):
    """frac15 object whose fused points were copied to base_rescue obj_<ident>."""
    xyz = np.load(OUT / 'base_rescue' / scene / f'intermediates/perception/objects/obj_{ident:03d}/points.npz')['xyz']
    objects = json.loads((OUT / 'fuse_frac15' / scene / 'intermediates/perception/objects.json').read_text())['objects']
    for o in objects:
        path = OUT / 'fuse_frac15' / scene / f"intermediates/perception/objects/obj_{o['object_id']:03d}/points.npz"
        if path.is_file():
            other = np.load(path)['xyz']
            if other.shape == xyz.shape and np.allclose(other, xyz):
                return o
    return None


totals = dict(added=0, matched=0, dropped=0, unmatched=0)
for scene in SCENES:
    base = manifest_ids('baseline', scene)
    added = sorted(set(manifest_ids('base_rescue', scene)) - set(base))
    m3, mr = metrics('t2p_final3', scene), metrics('t2p_rescue', scene)
    k3, kr = find(m3, 'matching'), find(mr, 'matching')
    print(f"\n== {scene}: final3 {m3.get('final_score', 0):.2f} tp/fp {k3['tp']}/{k3['fp']}  ->  rescue "
          f"{mr.get('final_score', 0):.2f} tp/fp {kr['tp']}/{kr['fp']}  added {added}")
    if not added:
        continue
    final = set(manifest_ids('t2p_rescue', scene))
    pairs = {p: g for g, p in kr['pairs']}
    pairs3 = {p: g for g, p in k3['pairs']}
    report = json.loads((OUT / 't2p_rescue/reports' / f'{scene}.json').read_text())
    for ident in added:
        totals['added'] += 1
        src = source_object(scene, ident)
        frames = len(src['observed_frames']) if src else None
        bbox = np.asarray(src['bbox_world']) if src and 'bbox_world' in src else None
        size = np.round(bbox[1] - bbox[0], 3).tolist() if bbox is not None else None
        if ident not in final:
            fate = 'DROPPED'
            totals['dropped'] += 1
        elif ident in pairs:
            fate = f'MATCHED gt {pairs[ident]}'
            totals['matched'] += 1
        else:
            fate = 'UNMATCHED (FP)'
            totals['unmatched'] += 1
        print(f"  obj {ident} (frac15 obj {src and src['object_id']}, {src and src.get('family')}, frames {frames}, "
              f"size {size}): {fate}")
        for hit in mentions(report, ident)[:6]:
            print('     report', hit)
    swapped = {p: (pairs3.get(p), pairs.get(p)) for p in set(pairs3) | set(pairs)
               if p not in added and pairs3.get(p) != pairs.get(p)}
    if swapped:
        print('  existing predictions whose match changed (final3 gt -> rescue gt):', swapped)
print('\nTOTALS', totals)
