"""Snap objects onto the grounded tabletop, then remove voxel collisions with small joint translations.

Collisions use the evaluator's own rule: local_features.voxelize builds occupied/core runs, and a pair collides when
core(A) meets occupied(B) or the reverse. Moves inside the loop are whole multiples of the 5 mm collision pitch, so
an object's runs shift exactly and are not re-voxelized; the final placement is re-voxelized and checked once.
"""
import numpy as np
import trimesh

from evaluation.local_features import voxelize
from evaluation.local_geometry import sample_surface
from evaluation.portable_metric import PROTOCOL, collision_free, overlap_witness, stable_seed

PITCH = PROTOCOL['collision']['pitch_m']


def collision_row(identity, mesh):
    """The evaluator's collision record for one dataset-world mesh."""
    vertices, faces = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    points = sample_surface(vertices, faces, PROTOCOL['object_points'], stable_seed('object'))
    try:
        collision = voxelize(dict(vertices=vertices, faces=faces), points)
    except ValueError as error:
        collision = dict(status=f'error: {error}', occupied=np.empty((0, 4), '<i4'), core=np.empty((0, 4), '<i4'))
    return dict(id=identity, bounds=np.array([vertices.min(0), vertices.max(0)]), collision=collision)


def translated(mesh, offset):
    return trimesh.Trimesh(mesh.vertices + offset, mesh.faces, visual=mesh.visual, process=False)


def flatten_table(mesh, top, margin):
    """Clamp table geometry above the observed top: generation bakes tabletop objects into the table."""
    vertices = mesh.vertices.copy()
    vertices[:, 2] = np.minimum(vertices[:, 2], top + margin)
    return trimesh.Trimesh(vertices, mesh.faces, visual=mesh.visual, process=False)


def carve_table(meshes, table, top, cfg, report):
    """Lower the table under each object resting near its top instead of lifting the object.

    Matching is AABB IoU, so a 1 cm lift can cost a small object its match; a local dent leaves the table's box alone.
    """
    vertices = meshes[table].vertices.copy()
    lo, hi = meshes[table].bounds
    carved = {}
    for i, mesh in meshes.items():
        if i == table:
            continue
        bottom, center = mesh.bounds[0, 2], mesh.bounds[:, :2].mean(0)
        if not (np.all((center >= lo[:2]) & (center <= hi[:2])) and abs(bottom - top) <= cfg['carve_max_m']):
            continue
        pad = cfg['carve_pad_m']
        inside = np.all((vertices[:, :2] >= mesh.bounds[0, :2] - pad) & (vertices[:, :2] <= mesh.bounds[1, :2] + pad), 1)
        inside &= vertices[:, 2] > bottom - cfg['carve_gap_m']
        inside &= vertices[:, 2] > top - cfg['carve_max_m'] - 0.05  # never touch legs or the underside
        vertices[inside, 2] = bottom - cfg['carve_gap_m']
        carved[i] = int(inside.sum())
    report['carved_vertices'] = carved
    return {**meshes, table: trimesh.Trimesh(vertices, meshes[table].faces, visual=meshes[table].visual, process=False)}


def table_level(meshes, table, top, cfg, report):
    """Height to flatten the table to: under every resting object that a lift would cost too much IoU.

    The evaluator replaces an open table component by its convex hull, so local dents do not free an object; the
    whole top has to come down. Lifting an object by d keeps about (h - d) / (h + d) of its box IoU, so objects with
    d > lift_fraction * h keep their place and the table drops instead, by at most drop_max_m.
    """
    level = top + cfg['flatten_margin_m']
    lo, hi = meshes[table].bounds
    for i, mesh in meshes.items():
        center, (bottom, height) = mesh.bounds[:, :2].mean(0), (mesh.bounds[0, 2], mesh.extents[2])
        if i == table or not np.all((center >= lo[:2]) & (center <= hi[:2])) or abs(bottom - top) > cfg['carve_max_m']:
            continue
        need = bottom - cfg['carve_gap_m']
        if level - need > cfg['lift_fraction'] * height:
            level = max(need, top - cfg['drop_max_m'])
    report['table_level'] = dict(level_m=round(float(level), 4), drop_from_top_m=round(float(top - level), 4))
    return level


def snap_to_top(meshes, table, top, cfg, report):
    """Rest objects whose bottom lies within snap_max_m of the tabletop on it (plus a small gap)."""
    lo, hi = meshes[table].bounds
    moved = {}
    for i, mesh in meshes.items():
        if i == table:
            continue
        center = mesh.bounds[:, :2].mean(0)
        gap = mesh.bounds[0, 2] - top
        if np.all((center >= lo[:2]) & (center <= hi[:2])) and abs(gap) <= cfg['snap_max_m']:
            dz = top + cfg['snap_gap_m'] - mesh.bounds[0, 2]
            meshes = {**meshes, i: translated(mesh, [0, 0, dz])}
            moved[i] = round(float(dz), 4)
    report['snapped_dz_m'] = moved
    return meshes


def resolve(rows, table, floor_z, cfg, report):
    """Integer-cell offsets that separate colliding pairs while keeping each object near its start.

    Table contacts and stacked pairs move the upper object up; side-by-side pairs move apart in xy.
    The table never moves. An object stops moving once it reaches max_shift_m.
    """
    ids = [r['id'] for r in rows if r['collision']['status'] == 'complete']
    rows = {r['id']: r for r in rows}
    offset = {i: np.zeros(3, int) for i in ids}
    limit = int(round(cfg['max_shift_m'] / PITCH))
    floor_cell = int(np.ceil((floor_z - PROTOCOL['collision']['tolerance_m']) / PITCH))

    def bounds(i):
        return rows[i]['bounds'] + offset[i] * PITCH

    def runs(i, key):
        o = offset[i]
        return rows[i]['collision'][key] + np.array([o[0], o[1], o[2], o[2]], '<i4')

    def collides(a, b):
        ba, bb = bounds(a), bounds(b)
        if np.any(np.minimum(ba[1], bb[1]) < np.maximum(ba[0], bb[0])):
            return False
        return (overlap_witness(runs(a, 'core'), runs(b, 'occupied')) is not None
                or overlap_witness(runs(b, 'core'), runs(a, 'occupied')) is not None)

    pairs = []
    for iteration in range(cfg['max_iterations']):
        pairs = [(a, b) for k, a in enumerate(ids) for b in ids[k + 1:] if collides(a, b)]
        low = [i for i in ids if i != table and bounds(i)[0, 2] < floor_z - PROTOCOL['collision']['tolerance_m']]
        if not pairs and not low:
            break
        step = {i: np.zeros(3, int) for i in ids}
        for i in low:
            step[i][2] = max(step[i][2], floor_cell - int(np.floor(bounds(i)[0, 2] / PITCH)))
        for a, b in pairs:
            if table in (a, b):
                step[b if a == table else a][2] = max(step[b if a == table else a][2], 1)
                continue
            ba, bb = bounds(a), bounds(b)
            if ba[0, 2] >= bb[:, 2].mean() or bb[0, 2] >= ba[:, 2].mean():
                upper = a if ba[0, 2] > bb[0, 2] else b
                step[upper][2] = max(step[upper][2], 1)
                continue
            direction = ba[:, :2].mean(0) - bb[:, :2].mean(0)
            direction = direction / (np.linalg.norm(direction) + 1e-9)
            cell = np.where(np.abs(direction) > 0.38, np.sign(direction), 0).astype(int)
            step[a][:2] += cell
            step[b][:2] -= cell
        for i in ids:
            if i == table:
                continue
            xy, dz = np.clip(step[i][:2], -1, 1), step[i][2]
            if np.abs(offset[i][:2] + xy).max() <= limit:
                offset[i][:2] += xy
            if dz > 1 or offset[i][2] + dz <= limit:  # floor lifts are never capped
                offset[i][2] += dz
    report['resolve'] = dict(iterations=iteration + 1, unresolved_pairs=[list(p) for p in pairs],
                             offsets_m={i: (offset[i] * PITCH).round(4).tolist() for i in ids if offset[i].any()})
    return {i: offset[i] * PITCH for i in ids}


def place_objects(meshes, table, top, floor_z, cfg, report):
    """Flatten and snap onto the table, resolve collisions, then verify with the evaluator's rule."""
    if table is not None and top is not None:
        if cfg.get('lower_table', False):
            meshes = {**meshes, table: flatten_table(meshes[table], table_level(meshes, table, top, cfg, report), 0.0)}
        elif cfg.get('flatten_table_top', False):
            meshes = {**meshes, table: flatten_table(meshes[table], top, cfg['flatten_margin_m'])}
        if cfg.get('snap', True):
            meshes = snap_to_top(meshes, table, top, cfg, report)
        if cfg.get('carve', False):
            meshes = carve_table(meshes, table, top, cfg, report)
    if cfg.get('resolve', True):
        rows = [collision_row(i, mesh) for i, mesh in meshes.items()]
        report['invalid_collision'] = {r['id']: r['collision']['status'] for r in rows
                                       if r['collision']['status'] != 'complete'}
        offsets = resolve(rows, table, floor_z, cfg, report)
        meshes = {i: translated(mesh, offsets[i]) if i in offsets and offsets[i].any() else mesh
                  for i, mesh in meshes.items()}
    rows = [collision_row(i, mesh) for i, mesh in meshes.items()]
    check = collision_free(rows, floor_z)
    report['final'] = dict(nonfree_ids=check['nonfree_ids'], collisions=check['collisions'], floor_z=floor_z)
    return meshes
