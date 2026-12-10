"""Full-gallery ranking and offline retrieval supervision, without registration."""

import numpy as np
import torch
from torch.nn import functional as F


def full_gallery_order(query, gallery, top_k=20):
    """Stable Euclidean ranking; preserves the original frozen gallery order."""
    if query.ndim != 2 or gallery.ndim != 2 or query.shape[1] != gallery.shape[1]:
        raise ValueError('Descriptor matrix dimensions differ')
    if len(gallery) < top_k or top_k < 1:
        raise ValueError('TopK must fit the full gallery')
    q, g = query.double(), gallery.double()
    distance = (q.square().sum(1, keepdim=True)+g.square().sum(1)[None]-2*q@g.T).clamp_min(0)
    return torch.argsort(distance, dim=1, stable=True)[:, :top_k]


def positive_nll(query, gallery, positives, eligible, temperature=.07):
    """Multi-positive contrastive loss; the 10--30m ambiguity band is ignored."""
    usable = positives.any(1)
    if not usable.any():
        raise ValueError('No supervised query has a positive in this gallery')
    score = F.normalize(query[usable], dim=-1)@F.normalize(gallery, dim=-1).T/temperature
    pos, allowed = positives[usable], eligible[usable]
    if (pos & ~allowed).any():
        raise ValueError('Every positive must be included in the denominator')
    return (torch.logsumexp(score.masked_fill(~allowed, -torch.inf), 1)
            -torch.logsumexp(score.masked_fill(~pos, -torch.inf), 1)).mean()


def retrieval_metrics(order, distance_xy):
    """Position-based proxies only; never called to construct model inputs."""
    order, distances = np.asarray(order), np.asarray(distance_xy)
    selected = np.take_along_axis(distances, order, 1)
    result = {'queries': len(order), 'queries_with_gallery_reference_within10m': int((distances <= 10).any(1).sum())}
    for radius in (10, 30):
        for k in (1, 5, 20):
            result[f'within{radius}m_recall_at{k}_count'] = int((selected[:, :k] <= radius).any(1).sum())
    result['median_nearest_top20_xy_m'] = float(np.median(selected.min(1)))
    return result
