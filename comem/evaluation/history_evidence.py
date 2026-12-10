"""Offline geometric evidence only; never imported by neural inference inputs."""

import numpy as np
from scipy.spatial import cKDTree


def points_array(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected nonempty finite [N,3] points')
    return points


def transform_points(points, transform):
    points = points_array(points)
    transform = np.asarray(transform, dtype=np.float64)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])):
        raise ValueError('Expected a finite homogeneous transform')
    return points @ transform[:3, :3].T + transform[:3, 3]


def denormalize(points, shift_and_scale):
    points = points_array(points)
    if shift_and_scale is None:
        return points
    values = np.asarray(shift_and_scale, dtype=np.float64).reshape(-1)
    if values.shape != (4,) or not np.isfinite(values).all() or values[3] <= 0:
        raise ValueError('Expected finite shift and positive scale')
    return points * values[3] + values[:3]


def voxel_centroids(points, size):
    points = points_array(points)
    if not np.isfinite(size) or size <= 0:
        raise ValueError('Positive voxel size required')
    keys = np.floor(points / size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.stack([np.bincount(inverse, weights=points[:, i]) for i in range(3)], axis=1)
    return sums / counts[:, None]


def fixed_reference_coverage(reference, current_tree, history_trees, radii):
    """Fixed target support and repeat-observed gain; no density-based denominator change."""
    reference = points_array(reference)
    if not history_trees:
        raise ValueError('At least one historical observation required')
    distances = np.stack([tree.query(reference, workers=1)[0] for tree in history_trees])
    current = current_tree.query(reference, workers=1)[0]
    result = {}
    for radius in radii:
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Positive support radius required')
        q = current < radius
        supported = distances < radius
        historical = supported.any(axis=0)
        repeated = supported.sum(axis=0) >= 2
        gain = ~q & historical
        result[str(radius)] = {
            'reference_points': len(reference),
            'current_fraction': float(q.mean()),
            'history_fraction': float(historical.mean()),
            'union_fraction': float((q | historical).mean()),
            'gain_fraction': float(gain.mean()),
            'gain_point_count': int(gain.sum()),
            'repeat_observed_gain_fraction': float((~q & repeated).mean()),
            'repeat_observed_gain_point_count': int((~q & repeated).sum()),
            'per_history_fraction': supported.mean(axis=1).tolist(),
        }
    return result


def history_novelty(history, current, radii, voxel):
    """New history geometry after common-frame deduplication, before reference comparison."""
    union = voxel_centroids(np.concatenate(history), voxel)
    distances = cKDTree(points_array(current)).query(union, workers=1)[0]
    observation_distances = np.stack([cKDTree(h).query(union, workers=1)[0] for h in history])
    return {'history_union_points': len(union), 'by_radius': {
        str(r): {'novel_fraction': float((distances >= r).mean()),
                 'repeat_observed_novel_fraction': float(((distances >= r)
                      & ((observation_distances < r).sum(axis=0) >= 2)).mean())}
        for r in radii}}
