"""Differentiable evidence weights and candidate refinement, with explicit discrete steps.

Same fixed initial poses and bounded consensus as V1. No truth argument exists.
All-one confidences reproduce V1; zero historical mass returns the raw current pose.
"""

import torch


def weighted_rigid_fit(source, reference, weights, *, check_gradient=True):
    selected = weights.detach() > 0
    if int(selected.sum()) < 3:
        return None, 'fewer-than-three-positive-pairs'
    x, y, w = source[selected], reference[selected], weights[selected]
    w = w/w.sum()
    xc, yc = (x*w[:, None]).sum(0), (y*w[:, None]).sum(0)
    covariance = (x-xc).T@(w[:, None]*(y-yc))
    u, singular, vh = torch.linalg.svd(covariance)
    if singular[1].detach().item() < 1e-10:
        return None, 'collinear-correspondences'
    # SVD gradients are singular at repeated singular values, although the fit can be valid.
    if check_gradient and covariance.requires_grad:
        gaps = (singular[:-1]-singular[1:]).detach().abs()
        if (gaps < 1e-10*singular[0].detach().clamp_min(1.)).any():
            return None, 'repeated-singular-values-in-gradient-path'
    correction = torch.eye(3, dtype=x.dtype, device=x.device)
    correction = correction.clone()
    correction[-1, -1] = torch.linalg.det(vh.T@u.T).detach()
    rotation = vh.T@correction@u.T
    top = torch.cat([rotation, (yc-rotation@xc)[:, None]], dim=1)
    transform = torch.cat([top, top.new_tensor([[0., 0., 0., 1.]])], dim=0)
    return transform, None


def _group(group, *, device, dtype):
    tensors = {k: torch.as_tensor(group[k], device=device, dtype=dtype)
               for k in ('source', 'reference', 'scores', 'estimated')}
    x, y, s = (tensors[k] for k in ('source', 'reference', 'scores'))
    p = torch.as_tensor(group.get('confidence', torch.ones_like(s)), device=device, dtype=dtype)
    if x.shape != y.shape or x.shape != (len(s), 3) or p.shape != s.shape or s.ndim != 1:
        raise ValueError('Invalid correspondence shapes')
    if tensors['estimated'].shape != (4, 4) or not all(torch.isfinite(v).all() for v in [*tensors.values(), p]):
        raise ValueError('Invalid/nonfinite evidence or pose')
    if (s < 0).any() or (p < 0).any() or (p > 1).any():
        raise ValueError('Nonnegative scores and [0,1] confidences required')
    if not len(s) or s.sum().item() == 0:
        return None
    # Match V1 exact pair deduplication. Confidence follows the strongest original score.
    pairs, inverse = torch.unique(torch.cat([x, y], -1), dim=0, return_inverse=True)
    strongest = s.new_full((len(pairs),), -1.).scatter_reduce(0, inverse, s, reduce='amax', include_self=True)
    index = torch.arange(len(s), device=device)
    eligible = torch.where(s == strongest[inverse], index, len(s))
    representative = torch.full((len(pairs),), len(s), dtype=torch.long, device=device)
    representative.scatter_reduce_(0, inverse, eligible, reduce='amin', include_self=True)
    return {**tensors, 'source': pairs[:, :3], 'reference': pairs[:, 3:],
            'weights': strongest/strongest.sum()*p[representative]}


def fuse_weighted_memory(current, histories, retained=(), *, history_mass=1., acceptance_radius=1.6,
                         refinements=5, device='cpu', dtype=torch.float64):
    if history_mass < 0 or acceptance_radius <= 0 or refinements < 0:
        raise ValueError('Invalid fusion settings')
    baseline = torch.as_tensor(current['estimated'], device=device, dtype=dtype)
    if baseline.shape != (4, 4) or not torch.isfinite(baseline).all():
        raise ValueError('Invalid original pose')
    def bypass():
        return {'estimated': baseline.clone(), 'selected': 'original-current', 'candidates': [],
                'usable_history_groups': 0, 'history_evidence_mass': 0., 'fit_failures': {}}
    if not histories or history_mass == 0:
        return bypass()
    hs = [(g, _group(g, device=device, dtype=dtype)) for g in histories]
    hs = [(g, e) for g, e in hs if e is not None and len(e['source']) >= 3]
    if not hs or sum(e['weights'].detach().sum().item() for _, e in hs) == 0:
        return bypass()
    c = _group(current, device=device, dtype=dtype)
    chunks = [] if c is None else [(c['source'], c['reference'], c['weights'])]
    chunks += [(e['source'], e['reference'], e['weights']*history_mass/len(hs)) for _, e in hs]
    x, y, w = [torch.cat([part[i] for part in chunks]) for i in range(3)]
    initial = [('original-current', baseline)]
    initial += [(g['id'], e['estimated']) for g, e in hs]
    initial += [(name, torch.as_tensor(t, dtype=dtype, device=device)) for name, t in retained]
    names = [name for name, _ in initial]
    if len(set(names)) != len(names):
        raise ValueError('Candidate names must be unique')
    candidates, failures = [], {}

    def residuals(t):
        return torch.linalg.vector_norm(x@t[:3, :3].T+t[:3, 3]-y, dim=-1)

    def add(name, t):
        if t.shape != (4, 4) or not torch.isfinite(t).all():
            raise ValueError('Invalid candidate transform')
        score = (w*(1-(residuals(t)/acceptance_radius).square()).clamp_min(0).square()).sum()
        candidates.append({'id': name, 'estimated': t, 'consensus': score})

    # V1 orders retained hypotheses after all primary hypotheses and refinements.
    for name, t in initial:
        add(name, t)
        refined = t
        for _ in range(refinements):
            mask = (residuals(refined).detach() < acceptance_radius).to(w.dtype)
            fitted, reason = weighted_rigid_fit(x, y, w*mask)
            if fitted is None:
                failures[reason] = failures.get(reason, 0)+1
                break
            refined = fitted
        add(name+'-joint-refined', refined)
    best = 0
    for i in range(1, len(candidates)):
        if candidates[i]['consensus'].detach().item() > candidates[best]['consensus'].detach().item()+1e-12:
            best = i
    return {'estimated': candidates[best]['estimated'], 'selected': candidates[best]['id'],
            'candidates': candidates, 'usable_history_groups': len(hs), 'fit_failures': failures,
            'history_evidence_mass': sum(e['weights'].sum() for _, e in hs)*history_mass/len(hs)}
