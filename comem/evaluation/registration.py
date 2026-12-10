"""Explicit temporal and denominator rules for fixed-candidate evaluation."""

from collections import deque
import math

import numpy as np


def causal_histories(observations, *, length=3, max_gap_seconds=3.):
    """Return prior IDs only; reset at session boundaries or missing-time gaps.

    Input records contain id, run and timestamp, in acquisition order. No poses,
    candidate identities or success labels are used to choose the history.
    """
    if length < 1 or max_gap_seconds <= 0:
        raise ValueError('History length and gap must be positive')
    history, result, seen = deque(maxlen=length), [], set()
    previous = None
    for row in observations:
        if row['id'] in seen or not math.isfinite(row['timestamp']):
            raise ValueError('Duplicate observation or invalid acquisition time')
        seen.add(row['id'])
        if previous is not None:
            gap = row['timestamp'] - previous['timestamp']
            if row['run'] == previous['run'] and gap <= 0:
                raise ValueError('Acquisition order is not strictly chronological')
            if row['run'] != previous['run'] or gap > max_gap_seconds:
                history.clear()
        result.append(list(history))
        history.append(row['id'])
        previous = row
    return result


def registration_success(rte, rre, *, rte_threshold=2., rre_threshold=5.):
    return bool(math.isfinite(rte) and math.isfinite(rre)
                and rte < rte_threshold and rre < rre_threshold)


def aggregate(rows):
    """Keep failures in the denominator and label error subsets explicitly."""
    rows = list(rows)
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Expected nonempty unique evaluated query IDs')
    if not all(math.isfinite(row[key]) for row in rows for key in ('rte', 'rre')):
        raise ValueError('Non-finite pose errors must not be silently excluded')
    successes = [row for row in rows if row['success']]
    def errors(subset):
        return {f'{stat}_{key}': float(fn([row[key] for row in subset])) if subset else None
                for stat, fn in [('mean', np.mean), ('median', np.median)]
                for key in ('rte', 'rre')}
    return {'count': len(rows), 'success_count': len(successes),
            'success_rate': len(successes) / len(rows),
            'all_queries_including_failures': errors(rows),
            'successful_queries_only': {'count': len(successes), **errors(successes)}}


def paired_outcomes(baseline, comparison):
    before = {row['id']: row for row in baseline}
    after = {row['id']: row for row in comparison}
    if (len(before) != len(baseline) or len(after) != len(comparison)
            or not before or before.keys() != after.keys()):
        raise ValueError('Paired comparison requires exactly the same unique queries')
    result = {'both_succeeded': [], 'recovered': [], 'lost': [], 'both_failed': []}
    for identifier, row in before.items():
        left, right = bool(row['success']), bool(after[identifier]['success'])
        key = ('both_succeeded' if left and right else 'recovered' if right
               else 'lost' if left else 'both_failed')
        result[key].append(identifier)
    return {key: {'count': len(ids), 'ids': ids} for key, ids in result.items()}
