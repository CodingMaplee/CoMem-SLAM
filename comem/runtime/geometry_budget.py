"""Observation-only, deterministic spatial sampling for equal-point controls."""

import numpy as np


def _mix64(values):
    # Integer overflow is intentional for this fixed SplitMix64 permutation.
    with np.errstate(over='ignore'):
        values = np.asarray(values, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def spatial_budget_indices(points, budget, *, seed=42, cell_m=1.):
    """One point per occupied cell before a second, until the exact budget.

    Cells and points within each cell have coordinate-derived seeded priorities.
    Labels, point source, registration outcomes and input ordering do not select
    points. Return indices in input order; a non-binding budget is an exact no-op.
    Equal coordinates are interchangeable; no duplicate coordinates are created.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected nonempty finite [N,3] points')
    if not isinstance(budget, (int, np.integer)) or budget <= 0 or not np.isfinite(cell_m) or cell_m <= 0:
        raise ValueError('Positive integer budget and spatial cell size required')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('Nonnegative integer seed required')
    if budget >= len(points):
        return np.arange(len(points))
    keys = np.floor(points / cell_m).astype(np.int64)
    cells, inverse = np.unique(keys, axis=0, return_inverse=True)
    bits = np.ascontiguousarray(points).view(np.uint64).reshape(-1, 3)
    point_priority = _mix64(bits[:, 0] ^ _mix64(bits[:, 1]) ^ _mix64(_mix64(bits[:, 2])) ^ np.uint64(seed))
    order = np.lexsort((points[:, 2], points[:, 1], points[:, 0], point_priority, inverse))
    sorted_cells = inverse[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_cells)) + 1]
    ranks = np.arange(len(points)) - np.repeat(starts, np.diff(np.r_[starts, len(points)]))
    signed = cells.astype(np.uint64)
    cell_priority = _mix64(signed[:, 0] ^ _mix64(signed[:, 1]) ^ _mix64(_mix64(signed[:, 2])) ^ np.uint64(seed))
    priority_order = np.lexsort((sorted_cells, cell_priority[sorted_cells], ranks))
    return np.sort(order[priority_order[:budget]])
