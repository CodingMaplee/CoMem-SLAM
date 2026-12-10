"""Observation-only correspondence sampling and invariant relation diagnostics."""
import numpy as np
from scipy.stats import rankdata

from comem.runtime.geometry_budget import spatial_budget_indices


def correspondence_indices(source, reference, scores, budget, seed=42):
    """Deduplicate exact point pairs, retain strongest score, then spatial sample."""
    x, y, w = map(np.asarray, (source, reference, scores))
    if x.shape != y.shape or x.shape != (len(w), 3) or w.ndim != 1:
        raise ValueError('Invalid correspondence shapes')
    if not all(np.isfinite(v).all() for v in (x, y, w)) or (w < 0).any() or budget < 1:
        raise ValueError('Invalid observed correspondence evidence')
    if not len(w):
        return np.empty(0, dtype=np.int64)
    _, inverse = np.unique(np.concatenate((x, y), axis=1), axis=0, return_inverse=True)
    order = np.lexsort((np.arange(len(w)), -w, inverse))
    ids = order[np.r_[True, np.diff(inverse[order]) != 0]]
    ids = ids[spatial_budget_indices(x[ids], min(budget, len(ids)), seed=seed)]
    return ids


def relation_features(x, y, a, b, *, radius=1.6, minimum_baseline=1.):
    """Input endpoints must share source/reference frames respectively. No GT."""
    ds = np.linalg.norm(np.asarray(x)[:, None] - np.asarray(a)[None], axis=-1)
    dr = np.linalg.norm(np.asarray(y)[:, None] - np.asarray(b)[None], axis=-1)
    delta = np.abs(ds - dr)
    valid = (ds >= minimum_baseline) & (dr >= minimum_baseline)
    kernel = np.exp(-np.square(delta / radius))
    return dict(delta=delta, kernel=kernel, valid=valid, source_distance=ds, reference_distance=dr)


def support(query, context, radius=1.6, minimum_baseline=1.):
    r = relation_features(query['source'], query['reference'], context['source'], context['reference'],
                          radius=radius, minimum_baseline=minimum_baseline)
    weights = np.maximum(np.asarray(context['scores'], dtype=np.float64), 0)[None] * r['valid']
    total = weights.sum(-1)
    return np.divide((r['kernel'] * weights).sum(-1), total, out=np.zeros(len(query['source'])), where=total > 0)


def binary_auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    pos = int(labels.sum()); neg = len(labels) - pos
    if not pos or not neg:
        return None
    return float((rankdata(scores)[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def quality_auc(scores, residuals, high=.5, bad=1.6):
    residuals = np.asarray(residuals)
    valid = (residuals < high) | (residuals > bad)
    return binary_auc(np.asarray(scores)[valid], residuals[valid] < high)
