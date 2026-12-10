"""Samford-only protocol; does not weaken the old held-out-forest safeguards."""

import numpy as np


SPLITS = ('train', 'validation', 'test')


def principal_partition(xy, quantiles=(1/3, 2/3)):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
        raise ValueError('Expected finite ground XY centres')
    origin = xy.mean(axis=0)
    axis = np.linalg.svd(xy-origin, full_matrices=False)[2][0]
    axis *= 1 if axis[np.argmax(np.abs(axis))] >= 0 else -1
    cuts = np.quantile((xy-origin) @ axis, quantiles)
    if len(cuts) != 2 or cuts[0] >= cuts[1]:
        raise ValueError('Invalid spatial partition')
    return {'origin_xy': origin.tolist(), 'axis_xy': axis.tolist(), 'cuts_m': cuts.tolist()}


def spatial_split(position_xy, partition, guard=45.):
    value = float((np.asarray(position_xy)-partition['origin_xy']) @ partition['axis_xy'])
    a, b = partition['cuts_m']
    if value < a-guard:
        return 'train'
    if a+guard < value < b-guard:
        return 'validation'
    if value > b+guard:
        return 'test'
    return 'buffer'


def projected_support(points, pose, partition):
    points, pose = np.asarray(points, dtype=np.float64), np.asarray(pose, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid cloud support')
    world_xy = (points @ pose[:3, :3].T + pose[:3, 3])[:, :2]
    values = (world_xy-partition['origin_xy']) @ partition['axis_xy']
    return [float(values.min()), float(values.max())]


def support_stays_in_split(bounds, split, partition):
    lower, upper = bounds
    a, b = partition['cuts_m']
    return (upper < a if split == 'train' else
            lower > a and upper < b if split == 'validation' else
            lower > b if split == 'test' else False)


def split_histories(names, observations, *, max_gap=3., length=3):
    """Past only, reset on a spatial boundary, a run change or a temporal gap."""
    output, history, previous = {}, [], None
    for name in names:
        row = observations[name]
        if previous is not None:
            gap = row['timestamp']-previous['timestamp']
            if gap <= 0:
                raise ValueError('Non-increasing observation time')
            if gap > max_gap or row['split'] != previous['split'] or row['run'] != previous['run']:
                history = []
        if row['split'] == 'buffer':
            history = []
        output[name] = list(history)
        if row['split'] != 'buffer':
            history = (history+[name])[-length:]
        previous = row
    return output


def uniform_subset(names, cap):
    if cap < 0:
        raise ValueError('Negative sample cap')
    return names if not cap or len(names) <= cap else [names[i] for i in np.linspace(0, len(names)-1, cap, dtype=int)]
