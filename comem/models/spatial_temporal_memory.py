"""Coordinate- and age-aware feature reads that preserve current geometry."""

import math

import torch
from torch import nn


class SpatialTemporalMemory(nn.Module):
    """Read caller-owned historical tokens already aligned to the current frame.

    Current features/coordinates are [B,N,C]/[B,N,3], history is [B,M,C]/
    [B,M,3], and ages are positive seconds [B,M]. True padding entries cannot
    contribute. No registration labels, truth poses or mutable state enter here.
    The result changes current features only; it never creates/moves points.
    """

    def __init__(self, dim=128, num_heads=4, hidden_dim=256,
                 initial_spatial_scale_m=5., residual_bound=.1):
        super().__init__()
        if min(dim, num_heads, hidden_dim) <= 0 or dim % num_heads:
            raise ValueError('Positive dimensions divisible by the number of heads required')
        if initial_spatial_scale_m <= 0 or not 0 < residual_bound <= 1:
            raise ValueError('Positive spatial scale and residual bound in (0,1] required')
        self.dim, self.num_heads = dim, num_heads
        self.residual_bound = float(residual_bound)
        self.query_norm, self.history_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.query_projection, self.key_projection, self.value_projection = (nn.Linear(dim, dim) for _ in range(3))
        self.log_spatial_scale = nn.Parameter(torch.full((num_heads,), math.log(initial_spatial_scale_m)))
        self.age_bias = nn.Linear(1, num_heads)
        self.null_projection = nn.Linear(dim, num_heads)
        self.output_projection = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim))
        # Exact original-model initialization, independent of memory content.
        for layer in (self.output_projection, self.ffn[-1], self.age_bias, self.null_projection):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, query_features, query_points, history_features, history_points,
                history_ages, history_padding_mask=None, *, return_diagnostics=False):
        q, h = query_features, history_features
        if q.ndim != 3 or q.shape[-1] != self.dim or not q.shape[0] or not q.shape[1]:
            raise ValueError('Nonempty query features [B,N,C] required')
        if query_points.shape != (*q.shape[:2], 3) or h.ndim != 3 or h.shape[0] != q.shape[0] or h.shape[-1] != self.dim:
            raise ValueError('Query coordinates/history feature shapes differ')
        if history_points.shape != (*h.shape[:2], 3) or history_ages.shape != h.shape[:2]:
            raise ValueError('History coordinates and ages must match tokens')
        tensors = [q, query_points, h, history_points, history_ages]
        if any(not t.is_floating_point() or t.device != q.device or t.dtype != q.dtype or not torch.isfinite(t).all() for t in tensors):
            raise ValueError('Inputs must be finite floating tensors of identical device/dtype')
        if history_padding_mask is None:
            history_padding_mask = torch.zeros(h.shape[:2], dtype=torch.bool, device=q.device)
        if history_padding_mask.shape != h.shape[:2] or history_padding_mask.dtype != torch.bool or history_padding_mask.device != q.device:
            raise ValueError('History padding mask must be bool [B,M] on the input device')
        valid = ~history_padding_mask
        if (history_ages[valid] <= 0).any():
            raise ValueError('History ages must be strictly positive: current/future tokens are not history')
        if h.shape[1] == 0:
            return (q, {'mean_null_probability': 1.}) if return_diagnostics else q
        batch, nodes, _ = q.shape
        head_dim = self.dim//self.num_heads
        qn, hn = self.query_norm(q), self.history_norm(h)
        qq = self.query_projection(qn).reshape(batch, nodes, self.num_heads, head_dim).transpose(1, 2)
        kk = self.key_projection(hn).reshape(batch, h.shape[1], self.num_heads, head_dim).transpose(1, 2)
        vv = self.value_projection(hn).reshape(batch, h.shape[1], self.num_heads, head_dim).transpose(1, 2)
        distances_squared = torch.cdist(query_points, history_points).square()
        scales = self.log_spatial_scale.exp().clamp_min(.01)
        logits = qq@kk.transpose(-1, -2)/math.sqrt(head_dim)
        logits = logits-distances_squared[:, None]/(2*scales[None, :, None, None].square())
        ages = torch.log1p(history_ages.clamp_min(0)/2).unsqueeze(-1)
        logits = logits+self.age_bias(ages).transpose(1, 2).unsqueeze(2)
        logits = logits.masked_fill(history_padding_mask[:, None, None], -torch.inf)
        # A count-corrected null token gives a genuine option to ignore history
        # rather than forcing softmax to allocate all mass to historical tokens.
        counts = valid.sum(dim=1).clamp_min(1).to(q.dtype)
        null = self.null_projection(qn).transpose(1, 2).unsqueeze(-1)+counts.log()[:, None, None, None]
        probabilities = torch.cat((logits, null), dim=-1).softmax(dim=-1)
        context = (probabilities[..., :-1]@vv).transpose(1, 2).reshape(batch, nodes, self.dim)
        delta = self.residual_bound*torch.tanh(self.output_projection(context)+self.ffn(context))
        delta = delta.masked_fill((~valid.any(dim=1))[:, None, None], 0)
        output = q+delta
        if return_diagnostics:
            return output, {'mean_null_probability': float(probabilities[..., -1].detach().mean()),
                            'mean_abs_feature_change': float(delta.detach().abs().mean()),
                            'spatial_scales_m': scales.detach().cpu().tolist()}
        return output
