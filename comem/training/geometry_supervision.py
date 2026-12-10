"""Differentiable coarse-patch geometry objectives; the original solver stays frozen."""

import torch


@torch.no_grad()
def geometry_targets(query_points, reference_points, indices, overlaps, *, positive_overlap=.1,
                     distance_cap_m=20.):
    """Derive supervision ONLY from offline GT patch overlaps.

    A valid correspondence can involve different patch centroids in cross-view
    data. Therefore positive patch pairs have zero geometric cost by definition;
    a wrong reference patch is charged its distance to the nearest supported
    reference patch (and conversely in the query frame). Unobserved nodes are
    not assigned fabricated matches. No truth pose is passed to the model.
    """
    if distance_cap_m <= 0 or not 0 <= positive_overlap < 1:
        raise ValueError('Positive distance cap and overlap threshold in [0,1) required')
    if query_points.ndim != 2 or reference_points.ndim != 2 or query_points.shape[-1] != 3 or reference_points.shape[-1] != 3:
        raise ValueError('Point arrays must be [N,3] and [M,3]')
    if indices.shape != (len(overlaps), 2) or indices.dtype != torch.long:
        raise ValueError('Sparse overlap indices and weights differ')
    if not all(torch.isfinite(x).all() for x in (query_points, reference_points, overlaps)):
        raise ValueError('Nonfinite geometry supervision')
    n, m = len(query_points), len(reference_points)
    positive = torch.zeros((n, m), dtype=torch.bool, device=query_points.device)
    accepted = indices[overlaps > positive_overlap]
    if len(accepted):
        positive[accepted[:, 0], accepted[:, 1]] = True
    valid_query, valid_reference = positive.any(dim=1), positive.any(dim=0)
    qdist = torch.cdist(query_points, query_points)
    rdist = torch.cdist(reference_points, reference_points)
    query_cost = query_points.new_zeros((n, m))
    reference_cost = query_points.new_zeros((n, m))
    for i in valid_query.nonzero(as_tuple=True)[0]:
        query_cost[i] = rdist[positive[i]].amin(dim=0).clamp_max(distance_cap_m)/distance_cap_m
    for j in valid_reference.nonzero(as_tuple=True)[0]:
        reference_cost[:, j] = qdist[positive[:, j]].amin(dim=0).clamp_max(distance_cap_m)/distance_cap_m
    return {'positive': positive, 'valid_query': valid_query, 'valid_reference': valid_reference,
            'query_cost': query_cost, 'reference_cost': reference_cost}


def original_dual_log_scores(query_features, reference_features):
    """Stable log of the official exp(-distance) dual normalization.

    Preserve the frozen backbone's existing normalization convention. This
    function does not silently normalize descriptor rows or change temperature.
    """
    if query_features.ndim != 2 or reference_features.ndim != 2 or query_features.shape[-1] != reference_features.shape[-1]:
        raise ValueError('Expected two feature matrices with a common channel dimension')
    logits = -(2-2*(query_features@reference_features.T)).clamp_min(0)
    return 2*logits-logits.logsumexp(dim=1, keepdim=True)-logits.logsumexp(dim=0, keepdim=True)


def patch_geometry_loss(prediction, targets, *, cost_weight=.25):
    """Train soft counterpart of the actual coarse-patch selector.

    Maximize probability of ANY supported patch (partial / one-to-many overlap)
    and minimize expected distance to supported patches. This is a geometric
    correspondence surrogate, NOT a differentiable final LGR pose loss.
    """
    if cost_weight < 0:
        raise ValueError('Negative geometric cost weight')
    positive, vq, vr = targets['positive'], targets['valid_query'], targets['valid_reference']
    if not vq.any() or not vr.any():
        raise ValueError('No geometric support: retain for evaluation, do not invent a positive training target')
    scores = original_dual_log_scores(prediction['anc_feats_coarse'], prediction['pos_feats_coarse'])
    if scores.shape != positive.shape:
        raise ValueError('Supervision and model node identities differ')
    row_logp = scores[vq].log_softmax(dim=1)
    col_logp = scores[:, vr].log_softmax(dim=0)
    row_mass = row_logp.masked_fill(~positive[vq], -torch.inf).logsumexp(dim=1)
    col_mass = col_logp.masked_fill(~positive[:, vr], -torch.inf).logsumexp(dim=0)
    nll = -.5*(row_mass.mean()+col_mass.mean())
    expected_cost = .5*((row_logp.exp()*targets['query_cost'][vq]).sum(dim=1).mean()+
                         (col_logp.exp()*targets['reference_cost'][:, vr]).sum(dim=0).mean())
    return {'loss': nll+cost_weight*expected_cost, 'patch_nll': nll, 'expected_geometric_cost': expected_cost}


@torch.no_grad()
def patch_precision(prediction, targets, count=100):
    scores = original_dual_log_scores(prediction['anc_feats_coarse'], prediction['pos_feats_coarse'])
    selected = scores.flatten().topk(min(count, scores.numel())).indices
    return float(targets['positive'].flatten()[selected].float().mean())
