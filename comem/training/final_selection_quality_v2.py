"""Separate success and within-success precision supervision; errors are labels only."""
import torch
from torch.nn import functional as F
from comem.training.final_selection import final_selection_loss


def final_selection_quality_loss(output, labels, cfg):
    total, parts = final_selection_loss(output, labels['native'], labels['original_success'], cfg)
    weight = cfg['quality_weight']
    if weight < 0: raise ValueError('Quality weight must be nonnegative')
    quality = output['scores'].sum()*0
    if weight:
        good = labels['native'] == 1
        strict = good & (labels['rte'] < 1.) & (labels['rre'] < 2.)
        ordinary = good & ~strict
        informative = strict.any(1) & ordinary.any(1)
        if informative.any():
            s = output['scores'][informative]
            preferred = s.masked_fill(~strict[informative], -torch.inf).max(1).values
            others = torch.logsumexp(s.masked_fill(~ordinary[informative], -torch.inf), 1)
            quality = F.softplus(others-preferred).mean()
    return total+weight*quality, {**parts, 'quality': quality}
