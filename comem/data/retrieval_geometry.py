"""Offline point support labels, separate from observed retrieval descriptors."""

import numpy as np
from scipy.spatial import cKDTree


def world_points(points, pose, origin):
    points = np.asarray(points, dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)
    return points@pose[:3, :3].T+(pose[:3, 3]-np.asarray(origin, dtype=np.float64))


def support_metrics(query, reference, radius=1.6, cell_m=2.0, reference_tree=None, query_tree=None):
    """Bidirectional fine-node proximity and spatial spread, not volume overlap."""
    q, r = np.asarray(query, dtype=float), np.asarray(reference, dtype=float)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1:] != (3,) or r.shape[1:] != (3,) or not len(q) or not len(r):
        raise ValueError('Nonempty [N,3] point arrays required')
    if not np.isfinite(q).all() or not np.isfinite(r).all() or radius <= 0 or cell_m <= 0:
        raise ValueError('Finite points and positive radii required')
    if np.any(q.max(0)+radius < r.min(0)) or np.any(r.max(0)+radius < q.min(0)):
        return {'query_coverage': 0., 'reference_coverage': 0., 'supported_query_nodes': 0,
                'supported_xy_cells': 0, 'supported_xy_span_m': 0., 'aabb_disjoint': True}
    qt = cKDTree(q) if query_tree is None else query_tree
    rt = reference_tree if reference_tree is not None else cKDTree(r)
    hits = rt.query(q)[0] < radius
    back = qt.query(r)[0] < radius
    matched = q[hits]
    cells = len(np.unique(np.floor((matched[:, :2]-q[:, :2].mean(0))/cell_m).astype(np.int64), axis=0)) if len(matched) else 0
    span = float(np.linalg.norm(np.ptp(matched[:, :2], axis=0))) if len(matched) else 0.
    return {'query_coverage': float(hits.mean()), 'reference_coverage': float(back.mean()),
            'supported_query_nodes': int(hits.sum()), 'supported_xy_cells': cells,
            'supported_xy_span_m': span, 'aabb_disjoint': False}


def support_class(metrics, policy):
    """Weak support stays unknown; original registration failure never defines negative."""
    positive = (metrics['query_coverage'] >= policy['positive_query_coverage']
        and metrics['reference_coverage'] >= policy['positive_reference_coverage']
        and metrics['supported_query_nodes'] >= policy['minimum_supported_query_nodes']
        and metrics['supported_xy_cells'] >= policy['minimum_supported_xy_cells']
        and metrics['supported_xy_span_m'] >= policy['minimum_supported_xy_span_m'])
    negative = (metrics['query_coverage'] < policy['negative_query_coverage']
                and metrics['reference_coverage'] < policy['negative_reference_coverage'])
    return 1 if positive else -1 if negative else 0
