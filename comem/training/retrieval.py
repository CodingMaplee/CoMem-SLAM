"""Separate geometric compatibility, frozen-backend utility and stability targets."""

import torch
from torch.nn import functional as F


def masked_positive_nll(scores, positives, eligible):
    if scores.shape != positives.shape or positives.shape != eligible.shape or (positives & ~eligible).any():
        raise ValueError('Invalid retrieval supervision masks')
    use = positives.any(1)
    if not use.any(): return scores.sum()*0
    s, p, e = scores[use], positives[use], eligible[use]
    return (torch.logsumexp(s.masked_fill(~e, -torch.inf), 1)-torch.logsumexp(s.masked_fill(~p, -torch.inf), 1)).mean()


def retrieval_loss(output, geometry, native, protected_reference, cfg):
    """Zero native outcome means UNKNOWN; a native failure need not be a geometry negative."""
    s, base = output['scores'], output['base_scores']
    utility = masked_positive_nll(s, native == 1, native != 0)
    geom = masked_positive_nll(output['geometry_scores'], geometry == 1, geometry != 0)
    use = protected_reference >= 0
    if use.any():
        q = base[use].softmax(-1).detach(); logp = s[use].log_softmax(-1)
        distill = (q*(base[use].log_softmax(-1).detach()-logp)).sum(-1).mean()
        selected = s[use].gather(1, protected_reference[use, None]).squeeze(1)
        boundary = torch.topk(s[use], cfg['top_k'], dim=-1).values[:, -1]
        retain = F.relu(boundary+cfg['retention_margin']-selected).mean()
    else:
        distill = s.sum()*0; retain = s.sum()*0
    total = utility+cfg['geometry_weight']*geom+cfg['distillation_weight']*distill+cfg['retention_weight']*retain
    return total, {'utility_nll': utility, 'geometry_nll': geom, 'distillation': distill, 'retention': retain}
