"""Bounded residual fine descriptor reader; original current features are a skip path."""

import math
import torch
from torch import nn


class FineTemporalMemoryV1(nn.Module):
    def __init__(self, dim=128, hidden_dim=64, residual_bound=.1, spatial_scale_m=3.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, hidden_dim, bias=False)
        self.key = nn.Linear(dim, hidden_dim, bias=False)
        self.value = nn.Linear(dim, hidden_dim, bias=False)
        self.age = nn.Linear(1, 1, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(spatial_scale_m)))
        self.output = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.age.weight)
        self.residual_bound = float(residual_bound)

    def forward(self, current_features, neighbor_features, neighbor_squared_distances,
                neighbor_ages, neighbor_masks, *, diagnostics=False):
        # All inputs are observed descriptors, predicted geometry or acquisition ages.
        if current_features.ndim != 2 or neighbor_features.shape[:2] != neighbor_masks.shape:
            raise ValueError('Expected [N,C] current and [N,K,C] local memory')
        if neighbor_features.shape[0] != len(current_features) or neighbor_features.shape[-1] != current_features.shape[-1]:
            raise ValueError('Fine descriptor dimensions differ')
        if neighbor_squared_distances.shape != neighbor_masks.shape or neighbor_ages.shape != neighbor_masks.shape:
            raise ValueError('Memory geometry dimensions differ')
        q = self.query(self.norm(current_features))
        k = self.key(self.norm(neighbor_features))
        scores = (q[:, None]*k).sum(-1)/math.sqrt(q.shape[-1])
        scores = scores-neighbor_squared_distances/(2*self.log_scale.exp().square())
        scores = scores+self.age(torch.log1p(neighbor_ages)[..., None])[..., 0]
        scores = scores.masked_fill(~neighbor_masks, -torch.inf)
        # Fixed null token makes all-unsupported rows exactly zero, without NaNs.
        weights = torch.cat([scores, scores.new_zeros((len(scores), 1))], -1).softmax(-1)[:, :-1]
        message = (weights[..., None]*self.value(self.norm(neighbor_features))).sum(1)
        support = weights.sum(-1, keepdim=True)
        direction = torch.tanh(self.output(message))
        direction = direction/direction.norm(dim=-1, keepdim=True).clamp_min(1.)
        delta = self.residual_bound*current_features.detach().norm(dim=-1, keepdim=True)*direction
        delta = delta*support
        enhanced = current_features+delta
        if not diagnostics:
            return enhanced
        ratio = delta.norm(dim=-1)/current_features.norm(dim=-1).clamp_min(1e-8)
        return enhanced, {'mean_residual_ratio': float(ratio.mean().detach()),
            'max_residual_ratio': float(ratio.max().detach()),
            'mean_non_null_probability': float(support.mean().detach()),
            'supported_fine_points': int(neighbor_masks.any(-1).sum()),
            'fine_points': len(current_features)}
