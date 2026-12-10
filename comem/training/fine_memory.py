"""Actual fine OT supervision, including unmatched-point dustbin labels."""

import torch


def fine_labels(query_points, reference_points, query_masks, reference_masks, truth, radius):
    """Training/evaluation labels only. T maps current query into reference."""
    aligned = query_points@truth[:3, :3].T+truth[:3, 3]
    distance2 = (aligned[:, :, None]-reference_points[:, None]).square().sum(-1)
    valid = query_masks[:, :, None]&reference_masks[:, None, :]
    positive = (distance2 < radius**2)&valid
    labels = torch.zeros((len(query_points), query_points.shape[1]+1, reference_points.shape[1]+1),
                         dtype=torch.bool, device=query_points.device)
    labels[:, :-1, :-1] = positive
    labels[:, :-1, -1] = query_masks&~positive.any(-1)
    labels[:, -1, :-1] = reference_masks&~positive.any(-2)
    return labels


def fine_loss(log_scores, labels):
    if log_scores.shape != labels.shape or not labels.any():
        raise ValueError('Nonempty fine correspondence/dustbin labels required')
    return -log_scores[labels].mean()
