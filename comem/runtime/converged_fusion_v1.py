"""Observation-only convergence controls for the frozen V1 joint fusion solver.

The original current/history hypotheses, evidence normalization, score and tie
rule are unchanged. Only the number of joint weighted-SVD refinements varies.
"""

import time

import numpy as np

from comem.runtime.joint_correspondence_evidence import _fit, _unique


def fuse_convergence(current, histories, retained, *, history_mass=1., acceptance_radius=1.6,
                     mode='fixed', refinements=5, min_refinements=5, max_refinements=20,
                     translation_tolerance=1e-4, rotation_tolerance_deg=1e-3, patience=2):
    """Refine each seed with fixed steps or a pose/mask convergence criterion.

    No intermediate-step candidates are added. Adaptive stopping requires both
    pose tolerances AND an unchanged inlier set for ``patience`` consecutive
    updates, after at least ``min_refinements`` updates. GT is not accepted.
    """
    if mode not in ('fixed', 'adaptive') or history_mass < 0 or acceptance_radius <= 0:
        raise ValueError('Invalid fusion mode or evidence budget')
    counts = (refinements, min_refinements, max_refinements, patience)
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in counts):
        raise ValueError('Refinement counts must be nonnegative integers')
    if not 1 <= patience or not 1 <= min_refinements <= max_refinements:
        raise ValueError('Invalid convergence budget')
    if translation_tolerance < 0 or rotation_tolerance_deg < 0:
        raise ValueError('Negative convergence tolerance')
    started = time.perf_counter()
    baseline = np.asarray(current['estimated'], dtype=np.float64)

    def fallback():
        return {'estimated': baseline.copy(), 'selected': 'original-current', 'candidates': [],
                'original_pose_retained': True, 'usable_history_groups': 0,
                'refinement_diagnostics': [], 'solver_seconds': time.perf_counter() - started}

    if not histories or history_mass == 0:
        return fallback()
    hs = [(g, _unique(g)) for g in histories]
    hs = [(g, e) for g, e in hs if e is not None and len(e[0]) >= 3]
    if not hs:
        return fallback()
    chunks = []
    c = _unique(current)
    if c is not None:
        chunks.append(c)
    chunks += [(x, y, w * history_mass / len(hs)) for _, (x, y, w) in hs]
    x, y, w = [np.concatenate([part[i] for part in chunks]) for i in range(3)]
    seeds = [('original-current', baseline.copy())] + [
        (g['id'], np.asarray(g['estimated'], dtype=np.float64).copy()) for g, _ in hs]
    seeds += [(name, np.asarray(t, dtype=np.float64).copy()) for name, t in retained]
    candidates, diagnostics, used = [], [], set()

    def residuals(t):
        return np.linalg.norm(x @ t[:3, :3].T + t[:3, 3] - y, axis=1)

    def add(name, t):
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError('Invalid candidate transform')
        d = residuals(t)
        score = float(np.sum(w * np.maximum(1 - (d / acceptance_radius) ** 2, 0) ** 2))
        candidates.append({'id': name, 'estimated': t.tolist(), 'consensus': score})

    for name, initial in seeds:
        if name in used or name + '-joint-refined' in used:
            raise ValueError('Hypothesis names must be unique')
        used.update((name, name + '-joint-refined'))
        add(name, initial)
        t, stable, updates = initial.copy(), 0, []
        limit = refinements if mode == 'fixed' else max_refinements
        reason = 'fixed-budget' if mode == 'fixed' else 'max-budget'
        for iteration in range(1, limit + 1):
            before_mask = residuals(t) < acceptance_radius
            fitted = _fit(x, y, w * before_mask)
            if fitted is None:
                reason = 'degenerate'
                break
            after_mask = residuals(fitted) < acceptance_radius
            dt = float(np.linalg.norm(fitted[:3, 3] - t[:3, 3]))
            dr = float(np.degrees(np.arccos(np.clip(
                (np.trace(t[:3, :3].T @ fitted[:3, :3]) - 1) / 2, -1, 1))))
            changes = int(np.count_nonzero(before_mask != after_mask))
            stable = stable + 1 if changes == 0 and dt <= translation_tolerance and dr <= rotation_tolerance_deg else 0
            updates.append({'iteration': iteration, 'translation_change_m': dt, 'rotation_change_deg': dr,
                            'inlier_mask_changes': changes, 'inliers': int(after_mask.sum()),
                            'stable_updates': stable})
            t = fitted
            if mode == 'adaptive' and iteration >= min_refinements and stable >= patience:
                reason = 'converged'
                break
        add(name + '-joint-refined', t)
        diagnostics.append({'id': name, 'iterations': len(updates), 'stop_reason': reason, 'updates': updates})
    best = 0
    for i in range(1, len(candidates)):
        if candidates[i]['consensus'] > candidates[best]['consensus'] + 1e-12:
            best = i
    return {'estimated': np.asarray(candidates[best]['estimated']), 'selected': candidates[best]['id'],
            'candidates': candidates, 'original_pose_retained': True, 'usable_history_groups': len(hs),
            'refinement_diagnostics': diagnostics, 'solver_seconds': time.perf_counter() - started}
