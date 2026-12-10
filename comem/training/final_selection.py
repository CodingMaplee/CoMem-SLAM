"""Success supervision of the score which actually chooses the final reference."""

import torch
from torch.nn import functional as F


def final_selection_loss(output, native, original_success, cfg):
    scores, base, delta = output['scores'], output['base_scores'], output['delta']
    if scores.shape != native.shape or original_success.shape != scores.shape[:1] or original_success.dtype != torch.bool:
        raise ValueError('Final selection supervision shapes differ')
    if not torch.isin(native, native.new_tensor([-1, 0, 1])).all(): raise ValueError('Unknown native label code')
    positive, negative = native == 1, native == -1
    informative = positive.any(1) & negative.any(1)
    if informative.any():
        s = scores[informative]; p = positive[informative]; n = negative[informative]
        # Multiple successes do not conceal a higher-scoring failed reference.
        best = s.masked_fill(~p, -torch.inf).max(1).values
        task = F.softplus(torch.logsumexp(s.masked_fill(~n, -torch.inf), 1)-best).mean()
    else: task = scores.sum()*0
    if original_success.any():
        reference = base[original_success].softmax(-1).detach()
        distillation = (reference*(base[original_success].log_softmax(-1).detach()-scores[original_success].log_softmax(-1))).sum(-1).mean()
    else: distillation = scores.sum()*0
    residual = delta.square().mean()
    total = task+cfg['distillation_weight']*distillation+cfg['residual_weight']*residual
    return total, {'ranking': task, 'distillation': distillation, 'residual': residual}
