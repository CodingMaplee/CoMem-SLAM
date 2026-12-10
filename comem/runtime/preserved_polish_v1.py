"""Append a bounded polish to intact frozen hard20 candidates.

The observation consensus, original candidate prefix and tie order are retained.
Both hard and consensus polish append exactly one terminal pose per old seed.
Retaining an original pose is not a guarantee of correct final selection.
"""

import copy
import time

import numpy as np

from comem.runtime.joint_correspondence_evidence import _fit, _unique
from comem.runtime.objective_aligned_fusion_v1 import consensus_irls_weights


def polish_preserved_candidates(current, histories, preserved_candidates, *, kind='consensus',
                                refinements=5, history_mass=1., acceptance_radius=1.6,
                                monotonic_tolerance=1e-12):
    """Observation-only boundary: no labels, truth, or error metrics accepted.

    ``preserved_candidates`` is the complete initial/terminal candidate list
    from an already frozen hard20 run on these same correspondences. Scores are
    recomputed to reject mismatched evidence; stored candidates are not changed.
    """
    if kind not in ('hard', 'consensus'):
        raise ValueError('Invalid polish kind')
    if not isinstance(refinements, int) or isinstance(refinements, bool) or refinements < 0:
        raise ValueError('Invalid polish budget')
    if not np.isfinite([history_mass, acceptance_radius, monotonic_tolerance]).all() or history_mass < 0 or acceptance_radius <= 0 or monotonic_tolerance < 0:
        raise ValueError('Invalid evidence or numerical tolerance')
    started=time.perf_counter(); baseline=np.asarray(current['estimated'],dtype=np.float64)
    if baseline.shape!=(4,4) or not np.isfinite(baseline).all():
        raise ValueError('Invalid current pose')

    def fallback():
        if preserved_candidates:
            raise ValueError('Nonempty preserved pool without usable history')
        return dict(estimated=baseline.copy(),selected='original-current',candidates=[],
            original_pose_retained=True,usable_history_groups=0,preserved_candidates=0,
            polish_diagnostics=[],solver_seconds=time.perf_counter()-started)

    if not histories or history_mass==0:
        return fallback()
    hs=[(g,_unique(g)) for g in histories]
    hs=[(g,e) for g,e in hs if e is not None and len(e[0])>=3]
    if not hs:return fallback()
    chunks=[];cur=_unique(current)
    if cur is not None:chunks.append(cur)
    chunks += [(x,y,w*history_mass/len(hs)) for _,(x,y,w) in hs]
    x,y,w=[np.concatenate([p[i] for p in chunks]) for i in range(3)]

    def distances(t):return np.linalg.norm(x@t[:3,:3].T+t[:3,3]-y,axis=1)
    def score(d):return float(np.sum(w*np.maximum(1-(d/acceptance_radius)**2,0)**2))

    candidates=copy.deepcopy(preserved_candidates)
    if not candidates or len(candidates)%2:
        raise ValueError('Expected complete initial/terminal candidate pairs')
    if candidates[0]['id']!='original-current' or candidates[0]['estimated']!=baseline.tolist():
        raise ValueError('Original current pose missing or altered')
    names=[c['id'] for c in candidates]
    if len(names)!=len(set(names)):
        raise ValueError('Duplicate original candidate IDs')
    for p in candidates:
        if set(p)!={'id','estimated','consensus'}:
            raise ValueError('Only observation pose and consensus fields are accepted')
        t=np.asarray(p['estimated'],dtype=np.float64)
        if t.shape!=(4,4) or not np.isfinite(t).all() or not np.isfinite(p['consensus']):
            raise ValueError('Invalid preserved pose/score')
        if abs(score(distances(t))-p['consensus'])>1e-10:
            raise ValueError('Preserved score does not match this evidence')
    count=len(candidates);diagnostics=[]
    for initial,terminal in zip(candidates[:count:2],candidates[1:count:2]):
        if terminal['id']!=initial['id']+'-joint-refined':
            raise ValueError('Incomplete original seed pair')
        name=initial['id']+'-post-refined'
        if name in names:raise ValueError('Polish ID collision')
        t=np.asarray(terminal['estimated'],dtype=np.float64).copy();updates=[];rejected=None
        reason='fixed-budget'
        for iteration in range(1,refinements+1):
            before=distances(t);before_score=score(before)
            effective=w*(before<acceptance_radius) if kind=='hard' else consensus_irls_weights(before,w,acceptance_radius)
            fitted=_fit(x,y,effective)
            if fitted is None:
                reason='degenerate';break
            after=distances(fitted);after_score=score(after)
            if kind=='consensus' and after_score<before_score-monotonic_tolerance:
                reason='numerical-score-decrease'
                rejected=dict(iteration=iteration,before_consensus=before_score,proposed_consensus=after_score)
                break
            dt=float(np.linalg.norm(fitted[:3,3]-t[:3,3]))
            dr=float(np.degrees(np.arccos(np.clip((np.trace(t[:3,:3].T@fitted[:3,:3])-1)/2,-1,1))))
            updates.append(dict(iteration=iteration,translation_change_m=dt,rotation_change_deg=dr,
                inlier_mask_changes=int(np.count_nonzero((before<acceptance_radius)!=(after<acceptance_radius))),
                inliers=int((after<acceptance_radius).sum()),before_consensus=before_score,after_consensus=after_score))
            t=fitted
        candidates.append(dict(id=name,estimated=t.tolist(),consensus=score(distances(t))))
        diagnostics.append(dict(id=initial['id'],iterations=len(updates),stop_reason=reason,updates=updates,rejected_update=rejected))
    winner=0
    for i in range(1,len(candidates)):
        if candidates[i]['consensus']>candidates[winner]['consensus']+1e-12:winner=i
    return dict(estimated=np.asarray(candidates[winner]['estimated']),selected=candidates[winner]['id'],
        candidates=candidates,original_pose_retained=True,usable_history_groups=len(hs),
        preserved_candidates=count,polish_diagnostics=diagnostics,solver_seconds=time.perf_counter()-started)
