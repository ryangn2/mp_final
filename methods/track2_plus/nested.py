"""Drop one prediction of each colliding pair whose boxes nest.

Perception returns group boxes ("two blue blocks"), so a group mesh often contains a member mesh, and generation
sometimes leaves a small part as its own instance inside a larger object. Either way the pair collides, so neither is
collision-free, and one of the two is a false positive. On Val, in 6 of 7 nested pairs the smaller box matched GT and
the larger (a group, 1.7-5.6x the volume) did not; the exception was a part 13x smaller than a matched object.
So a pair keeps its smaller box unless the volume ratio marks the smaller one as a fragment.
"""
import numpy as np

from evaluation.portable_metric import collision_free
from .collide import collision_row


def box_volume(bounds):
    return float(np.prod(bounds[1] - bounds[0]))


def drop_nested(meshes, table, cfg, report):
    rows = [collision_row(i, mesh) for i, mesh in meshes.items()]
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
        if contain >= cfg['min_contain']:
            pairs.append((contain, big, small, ratio))
    dropped = {}
    for contain, big, small, ratio in sorted(pairs, reverse=True):
        if big in dropped or small in dropped:
            continue
        victim = small if ratio > cfg['group_max_ratio'] else big
        dropped[victim] = dict(contain=round(contain, 3), ratio=round(ratio, 1), kept=big if victim == small else small)
    report['dropped'] = dropped
    return {i: mesh for i, mesh in meshes.items() if i not in dropped}
