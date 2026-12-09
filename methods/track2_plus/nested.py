"""Drop one prediction of each colliding pair whose boxes nest.

Perception returns group boxes ("two blue blocks"), so a group mesh often contains a member mesh, and generation
sometimes leaves a small part as its own instance inside a larger object. Either way the pair collides, so neither is
collision-free, and one of the two is a false positive. On Val, in 6 of 7 nested pairs the smaller box matched GT and
the larger (a group, 1.7-5.6x the volume) did not; the exception was a part 13x smaller than a matched object.
So a pair keeps its smaller box unless the volume ratio marks the smaller one as a fragment.

Boxes alone cannot tell a group box from a real container: on Val, 19 of 74 GT objects sit inside a GT container's box
(intersection over the smaller box >= 0.5). The optional container check keeps both boxes when the larger prediction's
own observed points are not explained by the predictions nested in it: a container leaves walls and a rim around its
contents, while a group box is the union of its members. Residual points are the larger object's points outside every
nested member's observed box (grown by a margin), and they must also surround the members in xy (angular sectors
around the members' centre), so a group with one undetected member does not pass.
"""
import numpy as np

from evaluation.portable_metric import collision_free
from .collide import collision_row


def box_volume(bounds):
    return float(np.prod(bounds[1] - bounds[0]))


def observed_box(points, margin):
    low, high = np.percentile(points, [1, 99], axis=0)
    return low - margin, high + margin


def container_evidence(big, members, observed, cfg):
    """Residual fraction and xy sector coverage of the larger object's points outside its nested members."""
    points = observed[big]
    outside = np.ones(len(points), bool)
    for member in members:
        low, high = observed_box(observed[member], cfg['margin_m'])
        outside &= ~np.all((points >= low) & (points <= high), 1)
    residual = points[outside]
    centre = np.mean([observed[m].mean(0) for m in members], 0)
    angles = np.arctan2(residual[:, 1] - centre[1], residual[:, 0] - centre[0])
    counts = np.bincount(((angles + np.pi) / (2 * np.pi) * cfg['sectors']).astype(int) % cfg['sectors'],
                         minlength=cfg['sectors'])
    return float(outside.mean()), int(np.sum(counts >= cfg['sector_points']))


def drop_nested(meshes, table, cfg, report, observed=None):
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
    check = cfg.get('container_check', {})
    containers = {}
    if check.get('enabled') and observed:
        for big in {p[1] for p in pairs}:
            members = [p[2] for p in pairs if p[1] == big and p[2] in observed]
            if big in observed and members:
                fraction, sectors = container_evidence(big, members, observed, check)
                containers[big] = dict(residual_fraction=round(fraction, 3), sectors=sectors,
                                       container=fraction >= check['min_residual_fraction'] and sectors >= check['min_sectors'])
        report['container_check'] = containers
    dropped = {}
    for contain, big, small, ratio in sorted(pairs, reverse=True):
        if big in dropped or small in dropped or containers.get(big, {}).get('container'):
            continue
        victim = small if ratio > cfg['group_max_ratio'] else big
        dropped[victim] = dict(contain=round(contain, 3), ratio=round(ratio, 1), kept=big if victim == small else small)
    report['dropped'] = dropped
    return {i: mesh for i, mesh in meshes.items() if i not in dropped}
