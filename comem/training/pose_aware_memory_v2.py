"""Offline labels and supervision; deliberately separate from inference APIs."""

import math

import torch
from torch.nn import functional as F


def correspondence_labels(group, current_to_map_truth, radius=1.6):
    if radius <= 0:
        raise ValueError('Positive label radius required')
    x, y = group['source'], group['reference']  # historical points already in CURRENT coordinates
    truth = torch.as_tensor(current_to_map_truth, dtype=x.dtype, device=x.device)
    residual = torch.linalg.vector_norm(x@truth[:3, :3].T+truth[:3, 3]-y, dim=-1)
    return (residual < radius).to(x.dtype)


def confidence_loss(logits, labels):
    if logits.shape != labels.shape or logits.ndim != 1:
        raise ValueError('Aligned confidence logits/labels required')
    # Natural prevalence: no arbitrary positive-class rebalancing that destroys calibration.
    return F.binary_cross_entropy_with_logits(logits, labels) if len(logits) else logits.sum()*0


def pose_components(poses, truth, translation_scale_m=2., rotation_scale_deg=5.):
    truth = torch.as_tensor(truth, device=poses.device, dtype=poses.dtype)
    translation = torch.linalg.vector_norm(poses[..., :3, 3]-truth[:3, 3], dim=-1)/translation_scale_m
    # Chord distance avoids acos' singular derivative at exact correct rotations.
    chord = (poses[..., :3, :3]-truth[:3, :3]).square().sum(dim=(-2, -1))
    rotation = chord/(8.*math.sin(math.radians(rotation_scale_deg)/2)**2)
    return translation, rotation


def final_pose_supervision(result, truth, original_pose, *, temperature=.1, preserve_margin=.02,
                           label_radius=1.6, histories=()):
    candidates = result['candidates']
    if not candidates:
        zero = result['estimated'].sum()*0
        return {'pose': zero, 'preserve': zero, 'selection': zero, 'supported': False}
    poses = torch.stack([c['estimated'] for c in candidates])
    scores = torch.stack([c['consensus'] for c in candidates])
    probabilities = (scores/temperature).softmax(0)
    translation, rotation = pose_components(poses, truth)
    quality_error = torch.log1p(translation.square())+torch.log1p(rotation)
    # No-overlap evidence must be trained as outlier, not pulled toward invented matches.
    supported = any(int(correspondence_labels(g, truth, label_radius).sum()) >= 3 for g in histories)
    if not supported:
        zero = scores.sum()*0
        return {'pose': zero, 'preserve': zero, 'selection': zero, 'supported': False}
    pose = (probabilities*quality_error).sum()
    bt, br = pose_components(torch.as_tensor(original_pose, dtype=poses.dtype, device=poses.device)[None], truth)
    baseline_good = bool((bt < 1).item() and (br < 1).item())
    preserve = (probabilities*((translation-bt-preserve_margin).clamp_min(0)
                                +(rotation-br-preserve_margin).clamp_min(0))).sum() if baseline_good else scores.sum()*0
    # Supervise ACTUAL candidate quality; never average transforms or backprop through argmax.
    target = (-quality_error.detach()/.25).softmax(0)
    selection = -(target*(scores/temperature).log_softmax(0)).sum()
    return {'pose': pose, 'preserve': preserve, 'selection': selection, 'supported': True}
