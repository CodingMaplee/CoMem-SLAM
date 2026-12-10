"""Training-only actual registration quality supervises late-fusion preference."""
import hashlib

import torch
from torch.nn import functional as F


def freeze_score_experts(model):
    """Update only the fusion MLP; both reference-scoring experts stay fixed."""
    for name, value in model.named_parameters():
        value.requires_grad_(name.startswith(('gate_trunk.', 'gate_output.')))
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def frozen_expert_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith(('gate_trunk.', 'gate_output.')):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def branch_quality_targets(output, labels, tie_tolerance=1e-6):
    """Prefer main success, then strict success, then smaller normalized error.

    The candidates come from independent expert Top1 choices, not their score
    magnitudes. Labels are actual CURRENT-cloud registration errors. Equal
    outcomes and unknown endpoint labels create no preferred-branch target.
    """
    current, history = output['current_scores'], output['history_scores']
    if current.ndim != 2 or history.shape != current.shape or labels['known'].shape != current.shape:
        raise ValueError('Aligned branch scores and per-reference labels required')
    i = torch.arange(len(current), device=current.device)
    j = torch.stack((current.argmax(1), history.argmax(1)), 1)
    known = labels['known'][i[:, None], j].all(1)
    rte = labels['rte'][i[:, None], j].double()
    rre = labels['rre'][i[:, None], j].double()
    finite = (torch.isfinite(rte) & torch.isfinite(rre) & (rte >= 0) & (rre >= 0)).all(1)
    if (known & ~finite).any():
        raise ValueError('Known branch outcomes must have finite nonnegative errors')
    valid = known & finite
    rte = torch.where(valid[:, None], rte, torch.zeros_like(rte))
    rre = torch.where(valid[:, None], rre, torch.zeros_like(rre))
    main = (rte < 2) & (rre < 5)
    strict = (rte < 1) & (rre < 2)
    error = torch.maximum(rte, rre / 2)
    utility = 2*main.double() + strict.double() + 1/(1+error)
    gap = utility[:, 1] - utility[:, 0]
    weight = torch.where(valid & (gap.abs() > tie_tolerance), gap.abs().clamp(max=1), torch.zeros_like(gap))
    return {'target': (gap > 0).double(), 'weight': weight, 'valid': valid,
            'current_selected': j[:, 0], 'history_selected': j[:, 1],
            'current_utility': utility[:, 0], 'history_utility': utility[:, 1]}


def balanced_branch_quality_loss(history_weight, targets):
    """Cost-weighted BCE, balanced between the two preference directions."""
    if history_weight.shape != targets['target'].shape or not torch.isfinite(history_weight).all() or (history_weight < 0).any() or (history_weight > 1).any():
        raise ValueError('One finite fusion probability per query required')
    eps = torch.finfo(history_weight.dtype).eps
    per_query = F.binary_cross_entropy(history_weight.clamp(eps, 1-eps), targets['target'].to(history_weight.dtype), reduction='none')
    parts = []
    for preferred in (0, 1):
        use = (targets['target'] == preferred) & (targets['weight'] > 0)
        if use.any():
            parts.append((per_query[use] * targets['weight'][use]).mean())
    return torch.stack(parts).mean() if parts else history_weight.sum()*0
