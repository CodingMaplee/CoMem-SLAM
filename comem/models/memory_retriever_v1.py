"""Reference-conditioned temporal scoring over an unchanged descriptor gallery."""

import math

import torch
from torch import nn


def original_scores(current, gallery, temperature=.07):
    """Exact original squared Euclidean ordering, in float64."""
    q, g = current.double(), gallery.double()
    d2 = (q.square().sum(1, keepdim=True)+g.square().sum(1)[None]-2*q@g.T).clamp_min(0)
    return -d2/temperature


class MemoryRetrieverV1(nn.Module):
    def __init__(self, dim=256, hidden_dim=64, residual_bound=1., temperature=.07):
        super().__init__()
        if dim < 1 or hidden_dim < 1 or residual_bound <= 0 or temperature <= 0:
            raise ValueError('Invalid memory retrieval dimensions/bounds')
        self.dim, self.hidden_dim = dim, hidden_dim
        self.residual_bound, self.temperature = residual_bound, temperature
        # Shared projection is used for current observations, histories and map references.
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU())
        self.age = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.pair_query = nn.Sequential(nn.Linear(4*hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.score_trunk = nn.Sequential(nn.LayerNorm(7*hidden_dim+1), nn.Linear(7*hidden_dim+1, 128),
                                         nn.GELU(), nn.Linear(128, 64), nn.GELU())
        self.utility_head = nn.Linear(64, 1)
        self.geometry_head = nn.Linear(64, 1)
        for layer in (self.utility_head, self.geometry_head):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)

    def forward(self, current, history, ages, valid, gallery, *, mode='memory', return_attention=False):
        if current.ndim != 2 or current.shape[-1] != self.dim or gallery.ndim != 2 or gallery.shape[-1] != self.dim:
            raise ValueError('Descriptors must have the configured dimension')
        if history.ndim != 3 or history.shape[0] != len(current) or history.shape[-1] != self.dim:
            raise ValueError('History must be [queries, slots, descriptor_dim]')
        if ages.shape != history.shape[:2] or valid.shape != ages.shape or valid.dtype != torch.bool:
            raise ValueError('History ages/mask dimensions differ')
        if mode not in ('memory', 'current-only'):
            raise ValueError('Unknown retrieval mode')
        if not torch.isfinite(current).all() or not torch.isfinite(gallery).all() or not torch.isfinite(history[valid]).all():
            raise ValueError('Nonfinite descriptor')
        if not torch.isfinite(ages[valid]).all() or (ages[valid] <= 0).any():
            raise ValueError('Memory must be strictly causal')
        base = original_scores(current, gallery, self.temperature)
        active = valid.any(1)
        # Current-only is a matched-capacity intervention with the original ages/mask.
        h = history if mode == 'memory' else current[:, None].expand_as(history)
        h = h.masked_fill(~valid[..., None], 0)
        observed = torch.cat((current[:, None], h), dim=1)
        observed_mask = torch.cat((torch.ones(len(current), 1, dtype=torch.bool, device=current.device), valid), dim=1)
        a = torch.cat((ages.new_zeros(len(current), 1), ages.masked_fill(~valid, 0)), dim=1)/6.
        tokens = self.project(observed)+self.age(torch.stack((a, torch.log1p(a)), -1))
        q = self.project(current)[:, None].expand(-1, len(gallery), -1)
        r = self.project(gallery)[None].expand(len(current), -1, -1)
        pair = self.pair_query(torch.cat((q, r, q*r, q-r), dim=-1))
        logits = torch.einsum('bgh,bsh->bgs', pair, self.key(tokens))/math.sqrt(self.hidden_dim)
        weights = logits.masked_fill(~observed_mask[:, None], -torch.inf).softmax(-1)
        context = torch.einsum('bgs,bsh->bgh', weights, self.value(tokens))
        raw_distance = (base*self.temperature).float()[..., None]
        feature = torch.cat((q, r, context, q*r, q-r, context*r, context-q, raw_distance), dim=-1)
        trunk = self.score_trunk(feature)
        delta = self.residual_bound*torch.tanh(self.utility_head(trunk).squeeze(-1))
        geom_delta = self.residual_bound*torch.tanh(self.geometry_head(trunk).squeeze(-1))
        # No-history rows exactly preserve the original retrieval after any training.
        delta = delta*active[:, None]; geom_delta = geom_delta*active[:, None]
        result = {'scores': base+delta.double(), 'geometry_scores': base+geom_delta.double(),
                  'base_scores': base, 'delta': delta}
        if return_attention: result['attention'] = weights
        return result
