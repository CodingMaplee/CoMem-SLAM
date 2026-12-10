"""Calibrated spatial memory: local token support and an effective null read."""

import math

import torch

from .spatial_temporal_memory import SpatialTemporalMemory


class SpatialTemporalMemoryV2(SpatialTemporalMemory):
    """Same parameters as V1; change only attention/null calibration.

    Null competition uses effective local spatial support, not the total number
    of distant tokens. The final residual is bounded by non-null probability,
    so a downstream LayerNorm cannot undo the decision to ignore history.
    """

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
            diagnostics = {'mean_null_probability': 1., 'mean_abs_feature_change': 0., 'max_residual_confidence': 0.}
            return (q, diagnostics) if return_diagnostics else q
        batch, nodes, _ = q.shape
        head_dim = self.dim//self.num_heads
        qn, hn = self.query_norm(q), self.history_norm(h)
        qq = self.query_projection(qn).reshape(batch, nodes, self.num_heads, head_dim).transpose(1, 2)
        kk = self.key_projection(hn).reshape(batch, h.shape[1], self.num_heads, head_dim).transpose(1, 2)
        vv = self.value_projection(hn).reshape(batch, h.shape[1], self.num_heads, head_dim).transpose(1, 2)
        distances_squared = torch.cdist(query_points, history_points).square()
        scales = self.log_spatial_scale.exp().clamp_min(.01)
        geometry = -distances_squared[:, None]/(2*scales[None, :, None, None].square())
        geometry = geometry.masked_fill(history_padding_mask[:, None, None], -torch.inf)
        ages = torch.log1p(history_ages.clamp_min(0)/2).unsqueeze(-1)
        logits = qq@kk.transpose(-1, -2)/math.sqrt(head_dim)+geometry+self.age_bias(ages).transpose(1, 2).unsqueeze(2)
        local_support = geometry.exp().sum(dim=-1, keepdim=True).clamp_min(1.)
        null = self.null_projection(qn).transpose(1, 2).unsqueeze(-1)+local_support.log()
        probabilities = torch.cat((logits, null), dim=-1).softmax(dim=-1)
        memory_mass = 1-probabilities[..., -1]
        conditional_context = (probabilities[..., :-1]@vv)/memory_mass.clamp_min(1e-6).unsqueeze(-1)
        context = conditional_context.transpose(1, 2).reshape(batch, nodes, self.dim)
        confidence = memory_mass.mean(dim=1).unsqueeze(-1)
        delta = confidence*self.residual_bound*torch.tanh(self.output_projection(context)+self.ffn(context))
        delta = delta.masked_fill((~valid.any(dim=1))[:, None, None], 0)
        output = q+delta
        if return_diagnostics:
            return output, {'mean_null_probability': float(probabilities[..., -1].detach().mean()),
                            'mean_abs_feature_change': float(delta.detach().abs().mean()),
                            'max_residual_confidence': float(confidence.detach().max()),
                            'spatial_scales_m': scales.detach().cpu().tolist()}
        return output
