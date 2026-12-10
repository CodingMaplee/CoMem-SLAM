"""Retain observation-derived historical initial poses without adding evidence mass."""

import numpy as np

from comem.runtime.joint_correspondence_evidence import _fit, _unique, fuse_correspondence_evidence


def fuse_with_retained_hypotheses(current, histories, retained, *, history_mass=1., acceptance_radius=1.6, refinements=5):
    """Use the original score and refinement for additional fixed initial poses.

    ``retained`` contains (name, estimated transform) pairs, never labels or truth.
    All original candidates are preserved in their original order. No additional
    correspondences or mass are added by retaining a pose. More initial poses can
    still introduce an incorrect winner; this is not a correctness guarantee.
    """
    result = fuse_correspondence_evidence(current, histories, history_mass=history_mass,
                                        acceptance_radius=acceptance_radius, refinements=refinements)
    if not result['candidates'] or not retained:
        return result
    hs = [(g, _unique(g)) for g in histories]
    hs = [(g, e) for g, e in hs if e is not None and len(e[0]) >= 3]
    chunks = []
    c = _unique(current)
    if c is not None: chunks.append(c)
    chunks += [(x, y, w*history_mass/len(hs)) for _, (x, y, w) in hs]
    x, y, w = [np.concatenate([part[i] for part in chunks]) for i in range(3)]
    candidates = list(result['candidates'])
    used_names = {c['id'] for c in candidates}

    def residuals(t): return np.linalg.norm(x@t[:3, :3].T+t[:3, 3]-y, axis=1)

    def add(name, t):
        distances = residuals(t)
        score = float(np.sum(w*np.maximum(1-(distances/acceptance_radius)**2, 0)**2))
        candidates.append({'id': name, 'estimated': t.tolist(), 'consensus': score})

    for name, initial in retained:
        if name in used_names or name+'-joint-refined' in used_names:
            raise ValueError('Retained hypothesis names must be unique')
        t = np.asarray(initial, dtype=np.float64)
        if t.shape != (4, 4) or not np.isfinite(t).all(): raise ValueError('Invalid retained pose')
        add(name, t)
        refined = t.copy()
        for _ in range(refinements):
            fitted = _fit(x, y, w*(residuals(refined) < acceptance_radius))
            if fitted is None: break
            refined = fitted
        add(name+'-joint-refined', refined)
        used_names.update((name, name+'-joint-refined'))
    winner = 0
    for i in range(1, len(candidates)):
        if candidates[i]['consensus'] > candidates[winner]['consensus']+1e-12: winner = i
    return {**result, 'estimated': np.asarray(candidates[winner]['estimated']),
            'selected': candidates[winner]['id'], 'candidates': candidates}
