"""Independent historical GeoTransformer with an internal temporal attention block."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class TemporalInteraction(nn.Module):
    def __init__(self, hidden_dim, context_dim, num_heads, bound=.1, scale_m=8.):
        super().__init__()
        self.num_heads, self.bound = num_heads, float(bound)
        self.history_norm = nn.LayerNorm(hidden_dim)
        self.current_norm = nn.LayerNorm(context_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(context_dim, hidden_dim, bias=False)
        self.value = nn.Linear(context_dim, hidden_dim, bias=False)
        self.age = nn.Linear(1, num_heads, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale_m)))
        self.output = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.age.weight)

    def forward(self, history, current, aligned_points, current_points, age):
        n, hidden = history.shape
        d = hidden//self.num_heads
        q = self.query(self.history_norm(history)).reshape(n, self.num_heads, d).transpose(0, 1)
        normalized = self.current_norm(current)
        k = self.key(normalized).reshape(len(current), self.num_heads, d).transpose(0, 1)
        v = self.value(normalized).reshape(len(current), self.num_heads, d).transpose(0, 1)
        squared = torch.cdist(aligned_points, current_points).square()
        spatial = -squared/(2*self.log_scale.exp().square().clamp_min(.01))
        local_count = spatial.exp().sum(-1, keepdim=True).clamp_min(1.)
        logits = q@k.transpose(-1, -2)/math.sqrt(d)+spatial[None]-local_count.log()[None]
        logits = logits+self.age(torch.log1p(age.reshape(1, 1))).reshape(self.num_heads, 1, 1)
        weights = torch.cat([logits, logits.new_zeros((self.num_heads, n, 1))], -1).softmax(-1)
        message = (weights[..., :-1]@v).transpose(0, 1).reshape(n, hidden)
        direction = torch.tanh(self.output(message))
        direction = direction/direction.norm(dim=-1, keepdim=True).clamp_min(1.)
        support = 1-weights[..., -1].mean(0, keepdim=False)[:, None]
        delta = self.bound*history.detach().norm(dim=-1, keepdim=True)*direction*support
        return history+delta, support


class MemoryGeoTransformerV1(nn.Module):
    """Only this copied history branch is augmented; the original current model is separate."""
    def __init__(self, template, fine_dim=128, temporal_bound=.1, fine_bound=.1, spatial_scale_m=8.):
        super().__init__()
        self.frozen = copy.deepcopy(template).eval().requires_grad_(False)
        hidden, context = template.in_proj.out_features, template.out_proj.out_features
        heads = template.transformer.layers[0].attention.attention.num_heads
        self.temporal = TemporalInteraction(hidden, context, heads, temporal_bound, spatial_scale_m)
        self.fine_norm = nn.LayerNorm(context)
        self.fine_context = nn.Linear(context, fine_dim, bias=False)
        nn.init.zeros_(self.fine_context.weight)
        self.fine_bound = fine_bound
        self.insertion_index = max(i for i, b in enumerate(template.transformer.blocks) if b == 'cross')

    def train(self, mode=True):
        super().train(mode)
        self.frozen.eval()
        return self

    def forward(self, source_features, source_points, reference_features, reference_points,
                current_features, current_points, estimated_source_to_current, age,
                source_fine_features, reference_fine_features,
                source_fine_to_node, reference_fine_to_node, *, diagnostics=False, enable_temporal=True):
        # No truth transform, target overlap, success flag or selected historical pose is accepted.
        h, r = self.frozen.in_proj(source_features)[None], self.frozen.in_proj(reference_features)[None]
        he = self.frozen.embedding(source_points[None])
        re = self.frozen.embedding(reference_points[None])
        t = estimated_source_to_current
        aligned = source_points@t[:3, :3].T+t[:3, 3]
        mass = h.new_zeros((h.shape[1], 1))
        transformer = self.frozen.transformer
        for i, block in enumerate(transformer.blocks):
            if i == self.insertion_index and enable_temporal:
                changed, mass = self.temporal(h[0], current_features, aligned, current_points, age)
                h = changed[None]
            layer = transformer.layers[i]
            if block == 'self':
                h, _ = layer(h, h, he)
                r, _ = layer(r, r, re)
            elif transformer.parallel:
                hn, _ = layer(h, r)
                rn, _ = layer(r, h)
                h, r = hn, rn
            else:
                h, _ = layer(h, r)
                r, _ = layer(r, h)
        h, r = self.frozen.out_proj(h)[0], self.frozen.out_proj(r)[0]

        def fine(features, context, node_ids):
            # A continuous coarse-to-fine path bypasses the discrete TopK indices.
            direction = torch.tanh(self.fine_context(self.fine_norm(context))[node_ids])
            direction = direction/direction.norm(dim=-1, keepdim=True).clamp_min(1.)
            return features+self.fine_bound*features.detach().norm(dim=-1, keepdim=True)*direction

        result = {'source_coarse_raw': h, 'reference_coarse_raw': r,
                  # Preserve the pinned model's across-node normalization in this new branch too.
                  'source_coarse': F.normalize(h, p=2, dim=0), 'reference_coarse': F.normalize(r, p=2, dim=0),
                  'source_fine': fine(source_fine_features, h, source_fine_to_node),
                  'reference_fine': fine(reference_fine_features, r, reference_fine_to_node)}
        if diagnostics:
            result['diagnostics'] = {'mean_temporal_non_null_probability': float(mass.mean()),
                'mean_source_fine_change': float((result['source_fine']-source_fine_features).norm(dim=-1).mean())}
        return result
