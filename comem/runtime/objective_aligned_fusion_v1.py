"""MM/IRLS refinement for the *unchanged* frozen V1 consensus objective.

For s=d^2/r^2, maximizing C=sum(w*(1-s)_+^2) is equivalent to minimizing
sum(w*rho(s)), where rho(s)=1-(1-s)_+^2 is concave in squared distance.
Its tangent gives weighted Procrustes weights w*(1-s)_+. This is not the
usual squared Tukey IRLS weight: our preserved scoring function has power2.
"""

import time

import numpy as np

from comem.runtime.joint_correspondence_evidence import _fit, _unique


def consensus_irls_weights(distances, weights, radius):
    """Observation-only tangent weights for the exact existing consensus."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid radius')
    d, w = np.asarray(distances, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    if d.shape != w.shape or (d < 0).any() or (w < 0).any() or not np.isfinite(d).all() or not np.isfinite(w).all():
        raise ValueError('Invalid residuals or weights')
    return w * np.maximum(1 - (d / radius)**2, 0)


def fuse_objective_aligned(current, histories, retained, *, history_mass=1., acceptance_radius=1.6,
                           mode='fixed', refinements=5, min_refinements=5, max_refinements=20,
                           translation_tolerance=1e-4, rotation_tolerance_deg=1e-3, patience=2,
                           monotonic_tolerance=1e-12):
    """Change joint refinement weights only; keep initial poses/score/tie rule.

    Each seed contributes only initial and terminal poses. Truth, labels and
    registration error are not accepted. The numerical monotonicity check is
    against the existing observation consensus, not a learned quality gate.
    """
    if mode not in ('fixed', 'adaptive'):
        raise ValueError('Invalid mode')
    scalars = (history_mass, acceptance_radius, translation_tolerance, rotation_tolerance_deg, monotonic_tolerance)
    if not np.isfinite(scalars).all() or history_mass < 0 or acceptance_radius <= 0 or min(scalars[2:]) < 0:
        raise ValueError('Invalid solver settings')
    counts = (refinements, min_refinements, max_refinements, patience)
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in counts):
        raise ValueError('Refinement counts must be nonnegative integers')
    if not 1 <= patience or not 1 <= min_refinements <= max_refinements:
        raise ValueError('Invalid convergence budget')
    started = time.perf_counter(); baseline = np.asarray(current['estimated'], dtype=np.float64)
    if baseline.shape != (4, 4) or not np.isfinite(baseline).all():
        raise ValueError('Invalid original pose')

    def fallback():
        return dict(estimated=baseline.copy(), selected='original-current', candidates=[],
            original_pose_retained=True, usable_history_groups=0, refinement_diagnostics=[],
            solver_seconds=time.perf_counter() - started)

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

    def distances(t):
        return np.linalg.norm(x @ t[:3, :3].T + t[:3, 3] - y, axis=1)

    def score(d):
        return float(np.sum(w * np.maximum(1 - (d / acceptance_radius)**2, 0)**2))

    def add(name, t):
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError('Invalid candidate transform')
        candidates.append(dict(id=name, estimated=t.tolist(), consensus=score(distances(t))))

    for name, initial in seeds:
        if name in used or name + '-joint-refined' in used:
            raise ValueError('Hypothesis names must be unique')
        used.update((name, name + '-joint-refined')); add(name, initial)
        t, stable, updates, rejected = initial.copy(), 0, [], None
        limit = refinements if mode == 'fixed' else max_refinements
        reason = 'fixed-budget' if mode == 'fixed' else 'max-budget'
        for iteration in range(1, limit + 1):
            before = distances(t); before_score = score(before)
            effective = consensus_irls_weights(before, w, acceptance_radius)
            fitted = _fit(x, y, effective)
            if fitted is None:
                reason = 'degenerate'; break
            after = distances(fitted); after_score = score(after)
            if after_score < before_score - monotonic_tolerance:
                reason = 'numerical-score-decrease'
                rejected = dict(iteration=iteration, before_consensus=before_score, proposed_consensus=after_score)
                break
            dt = float(np.linalg.norm(fitted[:3, 3] - t[:3, 3]))
            dr = float(np.degrees(np.arccos(np.clip((np.trace(t[:3, :3].T @ fitted[:3, :3])-1)/2, -1, 1))))
            changes = int(np.count_nonzero((before < acceptance_radius) != (after < acceptance_radius)))
            stable = stable + 1 if changes == 0 and dt <= translation_tolerance and dr <= rotation_tolerance_deg else 0
            updates.append(dict(iteration=iteration, translation_change_m=dt, rotation_change_deg=dr,
                inlier_mask_changes=changes, inliers=int((after < acceptance_radius).sum()), stable_updates=stable,
                before_consensus=before_score, after_consensus=after_score,
                effective_weight_sum=float(effective.sum())))
            t = fitted
            if mode == 'adaptive' and iteration >= min_refinements and stable >= patience:
                reason = 'converged'; break
        add(name + '-joint-refined', t)
        diagnostics.append(dict(id=name, iterations=len(updates), stop_reason=reason, updates=updates,
                                rejected_update=rejected))
    best = 0
    for i in range(1, len(candidates)):
        if candidates[i]['consensus'] > candidates[best]['consensus'] + 1e-12:
            best = i
    return dict(estimated=np.asarray(candidates[best]['estimated']), selected=candidates[best]['id'],
        candidates=candidates, original_pose_retained=True, usable_history_groups=len(hs),
        refinement_diagnostics=diagnostics, solver_seconds=time.perf_counter() - started)
