"""Support-surface completion: give tabletop-only table reconstructions legs down to the floor.

Steep camera orbits never observe the legs, so Fire3D reconstructs a slab. The floor is still visible around the
table, so its height comes from the predicted RGB-D. The legs are an amodal prior, not observed geometry.
"""
from pathlib import Path
import numpy as np
import trimesh


def drop_floor_patches(entries, meshes, cfg, report):
    """Remove floor detections: meshes wider than any table and thinner than one.

    GT never contains the floor. A floor patch (test_scene_019: 4.2 x 4.2 x 0.12 m) is a false positive, takes most of
    the scene's surface samples, exceeds the evaluator's voxel-run budget (zeroing collision for the scene) and wins
    find_table over the real tabletop.
    """
    dropped = [i for i, mesh in meshes.items()
               if mesh.extents[:2].max() > cfg['min_extent_m'] and mesh.extents[2] < cfg['max_height_m']]
    report['dropped'] = {i: np.round(meshes[i].extents, 3).tolist() for i in dropped}
    return [e for e in entries if e['instance_id'] not in dropped], {i: m for i, m in meshes.items() if i not in dropped}


def find_table(entries, meshes, min_extent=0.6):
    """Return the ID of the widest mesh labelled table, else the widest mesh overall."""
    def width(i):
        return float(np.min(meshes[i].extents[:2]))
    tables = [e['instance_id'] for e in entries if e['category'] == 'table' and width(e['instance_id']) >= min_extent]
    candidates = tables or [i for i in meshes if width(i) >= min_extent]
    return max(candidates, key=width) if candidates else None


def world_points(path):
    data = np.load(path)
    depth, K, T = data['depth'], data['K'], data['camera_to_world_cv']
    v, u = np.nonzero(data['valid'] & (depth > 0))
    z = depth[v, u]
    camera = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    return camera @ T[:3, :3].T + T[:3, 3]


def estimate_floor(rgbd, table_bounds, cfg):
    """Mode of predicted-depth heights in a band around the table footprint, well below the tabletop."""
    files = sorted(Path(rgbd).glob('frame_*.npz'))[::cfg['floor_frame_step']] if rgbd else []
    if not files:
        return None
    lo, hi = table_bounds
    center, half = (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2
    heights = []
    for path in files:
        points = world_points(path)
        offset = np.abs(points[:, :2] - center)
        ring = np.all(offset < half + cfg['floor_band_m'], 1) & ~np.all(offset < half + 0.05, 1)
        heights.append(points[ring & (points[:, 2] < hi[2] - 0.3), 2])
    heights = np.concatenate(heights)
    if len(heights) < cfg['floor_min_points']:
        return None
    counts, edges = np.histogram(heights, bins=np.arange(heights.min(), heights.max() + 0.02, 0.01))
    return float(edges[counts.argmax()] + 0.005)


def add_legs(mesh, floor_z, cfg):
    """Append four inset box legs from floor_z to the slab underside, sampling one tabletop texel."""
    lo, hi = mesh.bounds
    width, inset = cfg['leg_width_m'], cfg['leg_inset_m']
    bottom, top = floor_z + cfg['floor_margin_m'], lo[2] + cfg['leg_overlap_m']
    legs = []
    for x in (lo[0] + inset + width / 2, hi[0] - inset - width / 2):
        for y in (lo[1] + inset + width / 2, hi[1] - inset - width / 2):
            leg = trimesh.creation.box(extents=[width, width, top - bottom])
            leg.apply_translation([x, y, (top + bottom) / 2])
            legs.append(leg)
    legs = trimesh.util.concatenate(legs)
    uv = np.asarray(mesh.visual.uv)
    texel = uv[np.argmin(np.linalg.norm(mesh.vertices - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]], axis=1))]
    visual = trimesh.visual.TextureVisuals(uv=np.vstack([uv, np.tile(texel, (len(legs.vertices), 1))]),
                                          material=mesh.visual.material)
    return trimesh.Trimesh(np.vstack([mesh.vertices, legs.vertices]),
                           np.vstack([mesh.faces, legs.faces + len(mesh.vertices)]), visual=visual, process=False)


def central(points, bounds, fraction):
    lo, hi = bounds[0, :2], bounds[1, :2]
    margin = (hi - lo) * (1 - fraction) / 2
    return np.all((points[:, :2] > lo + margin) & (points[:, :2] < hi - margin), 1)


def observed_top(points, cfg):
    """Median height of the upper half of the table's fused points inside the central footprint."""
    bounds = np.stack([points.min(0), points.max(0)])
    inner = points[central(points, bounds, cfg['top_footprint_fraction'])]
    return float(np.median(inner[inner[:, 2] >= np.median(inner[:, 2]), 2])) if len(inner) else None


def mesh_top(mesh, cfg, target=None):
    """Median height of upward-facing surface samples inside the central footprint.

    With top_window_m set, only samples within that distance of the observed top count; top_percentile replaces the
    median. Otherwise samples must lie
    in the mesh's upper half, which picks the protrusions instead of the top when they rise above a thin slab
    (val_scene_005).
    """
    samples, faces = trimesh.sample.sample_surface(mesh, cfg['top_samples'], seed=0)
    up = (mesh.face_normals[faces, 2] > 0.9) & central(samples, mesh.bounds, cfg['top_footprint_fraction'])
    if cfg.get('top_window_m') is not None and target is not None:
        up &= np.abs(samples[:, 2] - target) <= cfg['top_window_m']
    else:
        up &= samples[:, 2] > mesh.bounds[:, 2].mean()
    if up.sum() < 100:
        return None
    # Generated slabs are hollow shells: the inner face of the bottom wall also faces up and holds about half the
    # up-facing area, so a median lands on either layer (val_scene_009). A high percentile picks the outer top.
    return float(np.percentile(samples[up, 2], cfg.get('top_percentile', 50)))


def with_vertices(mesh, vertices):
    return trimesh.Trimesh(vertices, mesh.faces, visual=mesh.visual, process=False)


def ground_table(entries, meshes, rgbd, observed, cfg, report):
    """Anchor the table's top surface to its fused points and its bottom to the estimated floor.

    A table with generated legs gets a vertical affine map (bottom -> floor, top surface -> observed top).
    A tabletop-only slab is shifted to the observed top, then given legs down to the floor.
    """
    table = find_table(entries, meshes)
    report['table_id'] = table
    if table is None:
        return meshes
    mesh = meshes[table]
    floor = estimate_floor(rgbd, mesh.bounds, cfg)
    report['floor_estimate_m'] = floor
    if floor is not None and floor > cfg.get('floor_max_m', np.inf):  # implausible: steep orbits see little floor
        report['floor_rejected_m'], floor = floor, None
    floor = (cfg['floor_fallback_m'] if floor is None else floor) + cfg['floor_margin_m']
    target = observed_top(observed[table], cfg) if table in observed else None
    current = mesh_top(mesh, cfg, target)
    slab = bool(mesh.extents[2] < cfg['slab_max_height_m'])
    report.update(table_z_range_m=mesh.bounds[:, 2].tolist(), table_thickness_m=float(mesh.extents[2]), slab=slab,
                  observed_top_m=target, mesh_top_m=current)
    if target is None or current is None or not cfg['anchor_top']:
        report['action'] = 'none'
        return meshes
    vertices = mesh.vertices.copy()
    if slab:
        vertices[:, 2] += target - current
        mesh = with_vertices(mesh, vertices)
        if mesh.bounds[0, 2] - floor > cfg['min_leg_length_m']:
            mesh = add_legs(mesh, floor - cfg['floor_margin_m'], cfg)
        report['action'] = 'shift_and_legs'
    else:
        bottom = mesh.bounds[0, 2]
        vertices[:, 2] = floor + (vertices[:, 2] - bottom) * (target - floor) / (current - bottom)
        mesh = with_vertices(mesh, vertices)
        report['action'] = 'vertical_affine'
    report['grounded_z_range_m'] = mesh.bounds[:, 2].tolist()
    return {**meshes, table: mesh}


def complete_table(entries, meshes, rgbd, cfg, report):
    table = find_table(entries, meshes)
    report['table_id'] = table
    if table is None:
        return meshes
    mesh = meshes[table]
    floor = estimate_floor(rgbd, mesh.bounds, cfg)
    report['floor_estimate_m'] = floor
    floor = cfg['floor_fallback_m'] if floor is None else floor
    slab = mesh.extents[2] < cfg['slab_max_height_m'] and mesh.bounds[0, 2] - floor > cfg['min_leg_length_m']
    report.update(table_z_range_m=mesh.bounds[:, 2].tolist(), table_thickness_m=float(mesh.extents[2]),
                  legs_added=bool(slab))
    if slab:
        meshes = {**meshes, table: add_legs(mesh, floor, cfg)}
    return meshes
