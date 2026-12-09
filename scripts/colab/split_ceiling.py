#!/usr/bin/env python3
"""D6b: how many GT objects inside merged (group) tracks would match if each track were split by 3D connectivity.

For every fuse_frac15 track whose box overlaps two or more Val foreground GT boxes (IoU >= 0.02), its fused points
are split into connected components (radius graph, components with >= 100 points), optionally after removing points
within a margin of the support plane (RANSAC on the track's lowest points: the usual plane-removal + Euclidean
clustering recipe for tabletop segmentation). Each GT object the track touches
counts as recovered if some component box reaches AABB IoU >= 0.25. Analysis only; GT never feeds the split.

    python scripts/colab/split_ceiling.py
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/colab'))
from evaluation.portable_metric import bbox_iou
from miss_taxonomy import OUT, PERCEPTION, REPORT, features

rng = np.random.default_rng(0)


def drop_plane(xyz, margin, iterations=200):
    """Remove the dominant near-horizontal plane among the lowest 30% of points (RANSAC, 4 mm inliers)."""
    low = xyz[xyz[:, 2] <= np.quantile(xyz[:, 2], .3)]
    best, plane = 0, None
    for _ in range(iterations):
        a, b, c = low[rng.choice(len(low), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if abs(normal[2]) < .9:
            continue
        count = np.sum(np.abs((low - a) @ normal) < .004)
        if count > best:
            best, plane = count, (a, normal * np.sign(normal[2]))
    if plane is None:
        return xyz
    return xyz[(xyz - plane[0]) @ plane[1] > margin]


def components(xyz, radius, margin=0., minimum=100):
    if len(xyz) > 20000:
        xyz = xyz[rng.choice(len(xyz), 20000, replace=False)]
    if margin:
        xyz = drop_plane(xyz, margin)
    pairs = cKDTree(xyz).query_pairs(radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xyz), len(xyz)))
    _, labels = connected_components(graph, directed=False)
    return [np.stack([xyz[labels == c].min(0), xyz[labels == c].max(0)])
            for c in np.unique(labels) if np.sum(labels == c) >= minimum]


missed = {(r['scene'], r['gt']) for r in json.loads(
    (OUT / 'diagnostics/d6_miss_taxonomy_t2p_rescue.json').read_text())['rows']}
for radius, margin in [(.005, 0), (.01, 0), (.02, 0), (.005, .01), (.01, .01), (.01, .02)]:
    touched = recovered = groups = gained = 0
    for scene in [f'val_scene_{i:03d}' for i in range(10)]:
        gt = {k: v for k, v in features(OUT / 't2p_final3' / scene / REPORT /
                                        'gt_renders/features_v3/features.json').items() if k != 1}
        run = OUT / 'fuse_frac15' / scene / PERCEPTION
        for o in json.loads((run / 'objects.json').read_text())['objects']:
            box = np.asarray(o['bbox_world'], float)
            inside = [g for g, b in gt.items() if bbox_iou(box, b) >= .02]
            if len(inside) < 2:
                continue
            groups += 1
            xyz = np.load(run / 'objects' / f"obj_{o['object_id']:03d}" / 'points.npz')['xyz'].astype(np.float64)
            parts = components(xyz, radius, margin)
            touched += len(inside)
            hits = [g for g in inside if any(bbox_iou(p, gt[g]) >= .25 for p in parts)]
            recovered += len(hits)
            gained += sum((scene, g) in missed for g in hits)
            if (radius, margin) == (.01, .01):
                print(scene[-3:], 'track', o['object_id'], 'GT', inside, 'parts', len(parts),
                      'recovered', hits, 'of them unmatched in t2p_rescue', [g for g in hits if (scene, g) in missed])
    print(f'radius {radius * 1e3:.0f} mm, plane margin {margin * 1e3:.0f} mm: {groups} group tracks touch {touched} GT objects; '
          f'{recovered} would match after a connectivity split, {gained} of them unmatched in t2p_rescue')
