"""Outcome-independent spatial sampling and complete-candidate recovery labels."""

import numpy as np
from scipy.spatial import cKDTree


def in_rectangle(xy, bounds, margin=0.):
    xy = np.asarray(xy)
    lo = np.asarray(bounds[:2]) + margin
    hi = np.asarray(bounds[2:]) - margin
    if np.any(hi <= lo):
        raise ValueError('Map margin removes the entire rectangle')
    return ((xy >= lo) & (xy < hi)).all(axis=-1)


def select_region_windows(world, times, eligible, config, prior_train, prior_validation):
    """Sample using metadata only; constrain every observation, not just the last."""
    xy, times = np.asarray(world)[:, :2], np.asarray(times)
    offsets = np.asarray(config['history_offsets'], dtype=int)
    if offsets[-1] != 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError('History offsets must increase strictly and end at current time')
    rng = np.random.default_rng(config['seed'])
    prior_distance = cKDTree(prior_train).query(xy)[0]
    old_validation_distance = cKDTree(prior_validation).query(xy)[0]
    selected, counts = {}, {}
    for split in ('train', 'validation'):
        bounds = config['regions_xy'][split]
        valid = np.asarray(eligible) & in_rectangle(xy, bounds, config['query_map_margin_m'])
        if split == 'validation':
            valid &= prior_distance >= config['prior_training_guard_m']
        pool = []
        for i in range(-int(offsets[0]), len(xy)):
            ids = i + offsets
            # Check intermediate poses too, including any gap between selected observations.
            if not valid[ids[0]:i+1].all():
                continue
            gaps = np.diff(times[ids])
            if np.any(gaps <= 0) or np.any(gaps > config['maximum_history_gap_seconds']):
                continue
            if split == 'validation' and old_validation_distance[i] < config['prior_validation_query_guard_m']:
                continue
            pool.append(i)
        counts[split] = len(pool)
        rng.shuffle(pool)
        keep = []
        for i in pool:
            if all(np.linalg.norm(xy[i] - xy[j]) >= config['query_min_spacing_m'] for j in keep):
                keep.append(i)
            if len(keep) == config[split + '_windows']:
                break
        if len(keep) < config[split + '_windows']:
            raise ValueError(f'Only {len(keep)} eligible {split} windows under the frozen sampling policy')
        selected[split] = [(i + offsets).tolist() for i in sorted(keep)]
    return selected, counts


def categorize_candidates(pairs, selected):
    if not pairs or selected < 0 or selected >= len(pairs):
        raise ValueError('Missing candidates or invalid baseline selection')
    positives = [i for i, row in enumerate(pairs) if row['success']]
    category = ('baseline_success' if pairs[selected]['success'] else
                'ranking_recoverable' if positives else 'no_successful_candidate')
    return category, positives
