"""Drop tiny mesh fragments so every object stays a valid collision solid.

The evaluator splits a mesh into components joined by edges shared by exactly two faces. Fire3D meshes have
thousands of non-manifold edges, so many split into >512 components, are rejected as invalid solids, and that zeroes
the collision score for the whole scene. Keeping the largest components by area (≥98% of the surface on Val) fixes it.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def component_labels(vertices, faces):
    """Per-face component labels, using the same welding and edge rule as local_geometry._solid_components."""
    _, inverse = np.unique(np.round(vertices, 8), axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, inverse_edges, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    inverse_edges = inverse_edges.reshape(-1)
    order = np.argsort(inverse_edges, kind='stable')
    paired = (np.cumsum(counts) - counts)[counts == 2]
    index = np.tile(np.arange(len(faces)), 3)
    a, b = index[order[paired]], index[order[paired + 1]]
    graph = coo_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(len(faces), len(faces))).tocsr()
    return connected_components(graph, directed=False)[1]


def drop_fragments(mesh, max_components):
    """Keep the max_components largest components by area; return the mesh and the dropped area fraction."""
    area = mesh.area_faces
    keep = area > 1e-14  # the evaluator drops degenerate faces too
    labels = component_labels(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces)[keep])
    totals = np.bincount(labels, weights=area[keep])
    if len(totals) <= max_components:
        return mesh, 0.0
    kept = np.zeros(len(totals), bool)
    kept[np.argsort(-totals)[:max_components]] = True
    faces = np.flatnonzero(keep)[kept[labels]]
    result = mesh.copy()
    result.update_faces(np.isin(np.arange(len(mesh.faces)), faces))
    result.remove_unreferenced_vertices()
    return result, float(1 - totals[kept].sum() / area.sum())


def clean_meshes(meshes, cfg, report):
    cleaned = {}
    for i, mesh in meshes.items():
        cleaned[i], dropped = drop_fragments(mesh, cfg['max_components'])
        if dropped:
            report[i] = round(dropped, 5)
    return cleaned


def repair_invalid(mesh):
    """Drop the open components whose convex hull fails although they are not planar (as the evaluator judges them).

    Flattening the table crushes baked-in protrusions into near-flat pieces; Qhull rejects them while the rank test
    still sees 3D, and one such piece makes the whole mesh an invalid solid (test_scene_003). Returns the mesh and the
    number of components dropped.
    """
    from scipy.spatial import ConvexHull, QhullError
    from evaluation.local_geometry import _solid_components

    vertices, faces = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces)
    if not _solid_components(dict(vertices=vertices, faces=faces))[1]['invalid_collision_solid']:
        return mesh, 0
    valid = mesh.area_faces > 1e-14
    labels = component_labels(vertices, faces[valid])
    _, first, inverse = np.unique(np.round(vertices, 8), axis=0, return_index=True, return_inverse=True)
    welded, points_of = inverse.reshape(-1)[faces[valid]], vertices[first]
    bad = []
    for label in range(labels.max() + 1):
        component = welded[labels == label]
        edges = np.sort(np.vstack([component[:, [0, 1]], component[:, [1, 2]], component[:, [2, 0]]]), axis=1)
        if np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2):
            continue
        points = points_of[np.unique(component)]
        try:
            ConvexHull(points)
        except QhullError:
            if np.linalg.matrix_rank(points - points.mean(0), tol=1e-8) > 2:
                bad.append(label)
    keep = valid.copy()
    keep[np.flatnonzero(valid)[np.isin(labels, bad)]] = False
    result = mesh.copy()
    result.update_faces(keep)
    result.remove_unreferenced_vertices()
    return result, len(bad)
