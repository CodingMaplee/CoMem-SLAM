"""Patch-local fine interaction, independent of the preserved original branch.

This is a current/map capability control, not a temporal-memory model. Inspired
by DFAT's local self/cross interaction; no external implementation is copied.
"""
import math

import torch
from torch import nn


class BoundedPatchAttention(nn.Module):
    def __init__(self, dim=128, hidden_dim=64, heads=4, residual_bound=.1):
        super().__init__()
        if hidden_dim % heads or not 0 < residual_bound <= 1:
            raise ValueError('Head divisibility and positive bounded residual required')
        self.heads, self.bound = heads, float(residual_bound)
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, hidden_dim, bias=False)
        self.key = nn.Linear(dim, hidden_dim, bias=False)
        self.value = nn.Linear(dim, hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, query, context, query_mask, context_mask):
        b, n, _ = query.shape
        d = self.query.out_features // self.heads
        split = lambda x: x.reshape(b, -1, self.heads, d).transpose(1, 2)
        q = split(self.query(self.norm(query)))
        normalized = self.norm(context)
        k, v = split(self.key(normalized)), split(self.value(normalized))
        logits = q @ k.transpose(-1, -2) / math.sqrt(d)
        logits = logits.masked_fill(~context_mask[:, None, None, :], -torch.inf)
        # Fixed null token handles empty patches without learning or NaNs.
        null = logits.new_zeros((b, self.heads, n, 1))
        weights = torch.cat((logits, null), -1).softmax(-1)[..., :-1]
        message = (weights @ v).transpose(1, 2).reshape(b, n, -1)
        direction = torch.tanh(self.output(message))
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1.)
        delta = self.bound * query.detach().norm(dim=-1, keepdim=True) * direction
        return query + delta * query_mask[..., None]


class LocalFineInteractionV1(nn.Module):
    """Shared source/reference weights, self then simultaneous cross attention.

``interaction=False`` is an equal-parameter self/self control. The model accepts
only observed patch features and masks; no poses, labels, histories or metrics.
    """
    def __init__(self, dim=128, hidden_dim=64, heads=4, residual_bound=.1):
        super().__init__()
        self.self_attention = BoundedPatchAttention(dim, hidden_dim, heads, residual_bound)
        self.cross_attention = BoundedPatchAttention(dim, hidden_dim, heads, residual_bound)

    def forward(self, query_features, reference_features, query_masks, reference_masks,
                *, interaction=True):
        for features, masks in ((query_features, query_masks), (reference_features, reference_masks)):
            if features.ndim != 3 or masks.shape != features.shape[:2] or masks.dtype != torch.bool:
                raise ValueError('Expected [patch,point,feature] and boolean masks')
        if query_features.shape[0] != reference_features.shape[0] or query_features.shape[-1] != reference_features.shape[-1]:
            raise ValueError('Paired patch batch and feature dimensions must match')
        q = self.self_attention(query_features, query_features, query_masks, query_masks)
        r = self.self_attention(reference_features, reference_features, reference_masks, reference_masks)
        if interaction:
            return (self.cross_attention(q, r, query_masks, reference_masks),
                    self.cross_attention(r, q, reference_masks, query_masks))
        return (self.cross_attention(q, q, query_masks, query_masks),
                self.cross_attention(r, r, reference_masks, reference_masks))
