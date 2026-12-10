"""A single local detail residual on an otherwise immutable, trained memory V1."""
import math

import torch
from torch import nn


class LocalDetailAttention(nn.Module):
    def __init__(self, dim=128, hidden=32, heads=4, neighbors=8,
                 radius_m=4., scale_m=2., bound=.03):
        super().__init__()
        if hidden % heads or neighbors < 1 or radius_m <= 0 or scale_m <= 0 or not 0 < bound <= 1:
            raise ValueError('Invalid local detail parameters')
        self.dim, self.heads, self.neighbors = dim, heads, neighbors
        self.radius_m, self.bound = float(radius_m), float(bound)
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, hidden, bias=False)
        self.key = nn.Linear(dim, hidden, bias=False)
        self.value = nn.Linear(dim, hidden, bias=False)
        self.output = nn.Linear(hidden, dim, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale_m)))
        nn.init.zeros_(self.output.weight)

    def forward(self, features, points, context_features, context_points):
        if features.ndim != 2 or features.shape[1] != self.dim or points.shape != (len(features), 3):
            raise ValueError('Expected source fine features and coordinates')
        if context_features.shape != (len(context_points), self.dim) or context_points.shape != (len(context_points), 3):
            raise ValueError('Expected context fine features and coordinates')
        if not all(torch.isfinite(x).all() for x in (features, points, context_features, context_points)):
            raise ValueError('Nonfinite local detail observations')
        if not len(features) or not len(context_features):
            return features
        # Neighborhood construction uses observations and a predicted relative
        # pose only. No global pose estimate, target labels or success enters.
        with torch.no_grad():
            dist2 = torch.cdist(points, context_points).square()
            distance, ids = dist2.topk(min(self.neighbors, len(context_points)), largest=False, sorted=True)
            mask = distance < self.radius_m ** 2
        n, k = ids.shape
        width = self.query.out_features // self.heads
        q = self.query(self.norm(features)).reshape(n, self.heads, width)
        normalized = self.norm(context_features)
        keys = self.key(normalized)[ids].reshape(n, k, self.heads, width)
        values = self.value(normalized)[ids].reshape(n, k, self.heads, width)
        logits = torch.einsum('nhd,nkhd->nhk', q, keys) / math.sqrt(width)
        logits = logits - distance[:, None] / (2 * self.log_scale.exp().square().clamp_min(.01))
        logits = logits.masked_fill(~mask[:, None], -torch.inf)
        # Fixed null token: empty/remote neighborhoods add exactly zero.
        weight = torch.cat([logits, logits.new_zeros((n, self.heads, 1))], -1).softmax(-1)[..., :-1]
        message = torch.einsum('nhk,nkhd->nhd', weight, values).reshape(n, -1)
        direction = torch.tanh(self.output(message))
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1.)
        return features + self.bound * features.detach().norm(dim=-1, keepdim=True) * direction


class V1LocalDetail(nn.Module):
    """Keep trained V1 coarse/fine/context paths; add one history-fine residual.

    Cross reads current fine observations near predicted aligned history points.
    Within reads raw history fine observations at native historical coordinates.
    Neither mode modifies the original current/map branch or the map descriptor.
    """
    def __init__(self, v1, mode, **config):
        super().__init__()
        if mode not in ('cross', 'within'):
            raise ValueError('Unknown context control')
        self.v1 = v1.eval().requires_grad_(False)
        self.mode = mode
        self.detail = LocalDetailAttention(**config)

    def train(self, mode=True):
        super().train(mode)
        self.v1.eval()
        return self

    def forward(self, *, source_fine_points, current_fine_points, current_fine_features, **original_inputs):
        with torch.no_grad():
            original = self.v1(**original_inputs)
        points = source_fine_points
        if self.mode == 'cross':
            relative = original_inputs['estimated_source_to_current']
            points = points @ relative[:3, :3].T + relative[:3, 3]
            cf, cp = current_fine_features, current_fine_points
        else:
            cf, cp = original_inputs['source_fine_features'], source_fine_points
        updated = self.detail(original['source_fine'], points, cf, cp)
        return {**original, 'source_fine': updated}
