"""Fixed robust solver retaining the original current pose as an explicit candidate."""

import numpy as np


def _fit(source, reference, weights):
    selected = weights > 0
    if selected.sum() < 3:
        return None
    x, y, w = source[selected], reference[selected], weights[selected]
    w = w/w.sum()
    xc, yc = (x*w[:, None]).sum(0), (y*w[:, None]).sum(0)
    covariance = (x-xc).T@(w[:, None]*(y-yc))
    u, singular, vt = np.linalg.svd(covariance)
    if singular[1] < 1e-10:
        return None
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T@u.T)
    rotation = vt.T@correction@u.T
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, yc-rotation@xc
    return transform


def _unique(group):
    source, reference, scores = [np.asarray(group[k], dtype=np.float64) for k in ('source', 'reference', 'scores')]
    if source.shape != reference.shape or source.shape != (len(scores), 3):
        raise ValueError('Correspondence shapes differ')
    if not all(np.isfinite(x).all() for x in (source, reference, scores)) or (scores < 0).any():
        raise ValueError('Nonfinite or negative correspondence evidence')
    if not len(scores) or not scores.sum():
        return None
    pairs, inverse = np.unique(np.concatenate([source, reference], -1), axis=0, return_inverse=True)
    strongest = np.zeros(len(pairs))
    np.maximum.at(strongest, inverse, scores)
    return pairs[:, :3], pairs[:, 3:], strongest/strongest.sum()


def fuse_correspondence_evidence(current, histories, *, history_mass=1., acceptance_radius=1.6, refinements=5):
    """No GT or learned quality gate; same fixed solver and frame mass for every arm.

    Raw current correspondences and its pose are never rewritten. Extra evidence
    may still cause a worse final choice; preserving candidates is not a safety guarantee.
    """
    baseline = np.asarray(current['estimated'], dtype=np.float64)
    if not histories or history_mass == 0:
        return {'estimated': baseline.copy(), 'selected': 'original-current', 'candidates': [],
                'original_pose_retained': True, 'usable_history_groups': 0}
    if history_mass < 0 or acceptance_radius <= 0 or refinements < 0:
        raise ValueError('Invalid evidence budget or solver configuration')
    hs = [(group, _unique(group)) for group in histories]
    hs = [(g, evidence) for g, evidence in hs if evidence is not None and len(evidence[0]) >= 3]
    if not hs:
        return {'estimated': baseline.copy(), 'selected': 'original-current', 'candidates': [],
                'original_pose_retained': True, 'usable_history_groups': 0}
    chunks = []
    c = _unique(current)
    if c is not None:
        chunks.append(c)
    for _, (x, y, w) in hs:
        chunks.append((x, y, w*history_mass/len(hs)))
    x, y, w = [np.concatenate([part[i] for part in chunks]) for i in range(3)]
    initial = [('original-current', baseline.copy())]+[(g['id'], np.asarray(g['estimated'], dtype=np.float64).copy()) for g, _ in hs]
    candidates = []

    def residuals(t):
        return np.linalg.norm(x@t[:3, :3].T+t[:3, 3]-y, axis=1)

    def add(name, t):
        if not np.isfinite(t).all() or t.shape != (4, 4):
            raise ValueError('Invalid candidate transform')
        distances = residuals(t)
        # Bounded continuous consensus with the same radius as original LGR.
        score = float(np.sum(w*np.maximum(1-(distances/acceptance_radius)**2, 0)**2))
        candidates.append({'id': name, 'estimated': t.tolist(), 'consensus': score})

    for name, t in initial:
        add(name, t)  # Preserve every original hypothesis even when its refinement drifts.
        refined = t.copy()
        for _ in range(refinements):
            fitted = _fit(x, y, w*(residuals(refined) < acceptance_radius))
            if fitted is None:
                break
            refined = fitted
        add(name+'-joint-refined', refined)
    best = 0
    for i in range(1, len(candidates)):
        if candidates[i]['consensus'] > candidates[best]['consensus']+1e-12:
            best = i
    return {'estimated': np.asarray(candidates[best]['estimated']), 'selected': candidates[best]['id'],
            'candidates': candidates, 'original_pose_retained': True, 'usable_history_groups': len(hs)}
