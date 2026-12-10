"""Short causal descriptor attention before full-gallery retrieval."""

import torch
from torch import nn
from torch.nn import functional as F


class GlobalDescriptorMemoryV1(nn.Module):
    def __init__(self, dim=256, hidden_dim=128, heads=4, residual_bound=0.25):
        super().__init__()
        if dim <= 0 or hidden_dim <= 0 or hidden_dim % heads or not 0 < residual_bound <= 1:
            raise ValueError('Invalid descriptor attention dimensions or bound')
        self.dim, self.residual_bound = dim, residual_bound
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim))
        self.age = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.attention = nn.MultiheadAttention(hidden_dim, heads, batch_first=True, dropout=0)
        self.output = nn.Sequential(nn.LayerNorm(2*hidden_dim), nn.Linear(2*hidden_dim, hidden_dim),
                                    nn.GELU(), nn.Linear(hidden_dim, dim))
        # Exact identity at step zero, with a nonzero derivative through this layer.
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, current, history, ages, valid, *, mode='memory'):
        if current.ndim != 2 or current.shape[-1] != self.dim:
            raise ValueError('current must be [batch, descriptor_dim]')
        if history.ndim != 3 or history.shape[0] != current.shape[0] or history.shape[2] != self.dim:
            raise ValueError('history must be [batch, slots, descriptor_dim]')
        if ages.shape != history.shape[:2] or valid.shape != ages.shape or valid.dtype != torch.bool:
            raise ValueError('ages and boolean valid mask must match history slots')
        if mode not in ('memory', 'current-only'):
            raise ValueError('Unknown descriptor memory mode')
        if not torch.isfinite(current).all() or not torch.isfinite(history[valid]).all():
            raise ValueError('Nonfinite observed descriptor')
        if (ages[valid] <= 0).any() or not torch.isfinite(ages[valid]).all():
            raise ValueError('History must be strictly in the past')
        active = valid.any(1)
        if not active.any():
            return current
        q = current[active]
        mask = valid[active]
        h = history[active] if mode == 'memory' else q[:, None].expand_as(history[active])
        # Padding contents must never influence attention or create masked NaNs.
        h = h.masked_fill(~mask[..., None], 0)
        a = ages[active].masked_fill(~mask, 0)/6.0
        keys = self.project(h)+self.age(torch.stack((a, torch.log1p(a)), -1))
        query = self.project(q)[:, None]
        context, _ = self.attention(query, keys, keys, key_padding_mask=~mask, need_weights=False)
        raw = self.output(torch.cat((query[:, 0], context[:, 0]), -1))
        delta = self.residual_bound*raw/raw.norm(dim=-1, keepdim=True).clamp_min(1)
        norm = q.norm(dim=-1, keepdim=True)
        candidate = F.normalize(q+delta, dim=-1)*norm
        anchor = F.normalize(q, dim=-1)*norm
        # Subtraction before addition makes zero residual bit-identical to input.
        enhanced = q+(candidate-anchor)
        result = current.clone()
        result[active] = enhanced
        return result


def nonlearned_descriptor(current, history, ages, valid, *, mode, decay_seconds=4.0):
    """Fixed controls; neither map coordinates nor labels enter this function."""
    if mode == 'baseline':
        return current
    if mode not in ('uniform', 'recency'):
        raise ValueError('Unknown fixed descriptor policy')
    h = history.masked_fill(~valid[..., None], 0)
    if mode == 'uniform':
        mixed = current+h.sum(1)
    else:
        weights = torch.exp(-ages.masked_fill(~valid, 0)/decay_seconds)*valid
        past = (h*weights[..., None]).sum(1)/weights.sum(1, keepdim=True).clamp_min(1e-12)
        mixed = .75*current+.25*past
    out = F.normalize(mixed, dim=-1)*current.norm(dim=-1, keepdim=True)
    return torch.where(valid.any(1, keepdim=True), out, current)
