"""One correspondence-relation attention layer; all geometry is observation-only."""
import math

import torch
from torch import nn

NODE_KEYS = {'source', 'reference', 'features', 'scores', 'observation', 'valid'}


class TemporalGeometryAttention(nn.Module):
    def __init__(self, hidden=32, heads=4, bound=.2, radius=1.6, minimum_baseline=1.):
        super().__init__()
        if hidden % heads or bound <= 0 or radius <= 0 or minimum_baseline < 0:
            raise ValueError('Invalid relation attention configuration')
        self.hidden, self.heads, self.bound = hidden, heads, float(bound)
        self.radius, self.minimum_baseline = float(radius), float(minimum_baseline)
        self.embedding = nn.Sequential(nn.Linear(4, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.edge = nn.Sequential(nn.Linear(4, hidden), nn.GELU())
        self.edge_bias = nn.Linear(hidden, heads)
        self.edge_value = nn.Linear(hidden, hidden, bias=False)
        self.state = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.GELU())
        self.quality = nn.Linear(hidden, 1)
        self.residual = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, query, context):
        if set(query) != NODE_KEYS or set(context) != NODE_KEYS:
            raise ValueError('Only observation node fields are accepted')
        n, k = len(query['source']), len(context['source']); width = self.hidden // self.heads
        qh, ch = self.embedding(query['features']), self.embedding(context['features'])
        q = self.query(qh).reshape(n, self.heads, width)
        key = self.key(ch).reshape(k, self.heads, width)
        value = self.value(ch).reshape(k, self.heads, width)
        ds = torch.cdist(query['source'], context['source'])
        dr = torch.cdist(query['reference'], context['reference'])
        delta = (ds - dr).abs() / self.radius
        same = query['observation'][:, None] == context['observation'][None]
        compatibility = torch.exp(-delta.square())
        features = torch.stack((delta.clamp_max(10), compatibility,
                                torch.log1p((ds + dr) / 2) / 4, same.to(ds.dtype)), -1)
        edge = self.edge(features)
        logits = torch.einsum('nhd,khd->nhk', q, key) / math.sqrt(width)
        logits = logits + self.edge_bias(edge).permute(0, 2, 1) - delta.square().clamp_max(20)[:, None]
        valid = ((ds >= self.minimum_baseline) & (dr >= self.minimum_baseline)
                 & query['valid'][:, None] & context['valid'][None])
        pair_logits = logits.mean(1)
        attention = logits.masked_fill(~valid[:, None], -torch.inf)
        weight = torch.cat((attention, attention.new_zeros((n, self.heads, 1))), -1).softmax(-1)[..., :-1]
        edge_value = self.edge_value(edge).reshape(n, k, self.heads, width)
        message = torch.einsum('nhk,nkhd->nhd', weight, value[None] + edge_value).reshape(n, self.hidden)
        mass = weight.sum(-1).mean(1)
        support = (weight.mean(1) * compatibility).sum(-1)
        state = self.state(torch.cat((qh, message, mass[:, None], support[:, None]), -1))
        residual = self.bound * torch.tanh(self.residual(state).squeeze(-1)) * mass
        residual = residual * query['valid']
        return dict(delta=residual, quality_logits=self.quality(state).squeeze(-1),
                    pair_logits=pair_logits, pair_valid=valid, support=support, non_null_mass=mass)
