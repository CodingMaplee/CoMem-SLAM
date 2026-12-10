"""V1 temporal reader plus explicit unchanged-metric history/candidate distances.

Core V1 reading and MSGV residual logic are copied without editing the frozen V1.
The only architecture change is ten extra raw metric features at the final trunk.
"""

import math

import torch
from torch import nn


from comem.models.final_memory_selector_v1 import msgv_logits


class MetricMemorySelectorV3(nn.Module):
    def __init__(self, dim=256, hidden_dim=64, spectral_dim=896, spatial_dim=3, residual_bound=4.):
        super().__init__()
        if min(dim, hidden_dim, spectral_dim, spatial_dim) < 1 or residual_bound <= 0:
            raise ValueError('Invalid final selector dimensions/bound')
        self.dim, self.spectral_dim, self.spatial_dim = dim, spectral_dim, spatial_dim
        self.hidden_dim, self.residual_bound = hidden_dim, residual_bound
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU())
        self.spectral_project = nn.Sequential(nn.LayerNorm(spectral_dim), nn.Linear(spectral_dim, hidden_dim), nn.GELU())
        self.spatial_project = nn.Linear(spatial_dim, hidden_dim)
        self.evidence_norm = nn.LayerNorm(hidden_dim)
        self.age = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.pair_query = nn.Sequential(nn.Linear(5*hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.trunk = nn.Sequential(nn.LayerNorm(8*hidden_dim+14), nn.Linear(8*hidden_dim+14, 128),
                                   nn.GELU(), nn.Linear(128, 64), nn.GELU())
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    @staticmethod
    def metric_features(current, history, ages, valid, references, mode):
        if history.shape[1] != 3:
            raise ValueError('MetricV3 predeclares exactly3 padded past slots')
        h = history if mode == 'memory' else current[:, None].expand_as(history)
        cd = (current[:, None]-references).square().sum(-1)
        # Mask before subtraction so padded NaN/garbage slots are never evidence.
        h = torch.where(valid[..., None], h, current[:, None])
        hd = (h[:, :, None]-references[:, None]).square().sum(-1)
        count = valid.sum(1).clamp_min(1)[:, None]
        mean = (hd*valid[..., None]).sum(1)/count
        minimum = hd.masked_fill(~valid[..., None], torch.inf).min(1).values
        active = valid.any(1)[:, None]
        mean = torch.where(active, mean, cd); minimum = torch.where(active, minimum, cd)
        latest = ages.masked_fill(~valid, torch.inf).argmin(1)
        latest = hd[torch.arange(len(hd), device=hd.device), latest]
        weights = torch.exp(-ages.masked_fill(~valid, 0)/4)*valid
        weights = weights/weights.sum(1, keepdim=True).clamp_min(1e-12)
        recent = (hd*weights[..., None]).sum(1)
        recent = torch.where(active, recent, cd)
        hq = ((h-current[:, None]).square().sum(-1)*weights).sum(1)[:, None].expand_as(cd)
        gap = recent-recent.min(1, keepdim=True).values
        return torch.stack((cd, hd[:,0], hd[:,1], hd[:,2], mean, minimum, latest, recent, hq, gap), -1)

    def forward(self, current, history, ages, valid, references, beta, spectral, spatial, retrieval,
                *, mode='memory', return_attention=False):
        if current.ndim != 2 or current.shape[-1] != self.dim:
            raise ValueError('Current descriptors must be [batch, dim]')
        b = len(current)
        if references.ndim != 3 or references.shape[0] != b or references.shape[-1] != self.dim or references.shape[1] < 1:
            raise ValueError('Reference descriptors must be [batch, candidates, dim]')
        k = references.shape[1]
        if history.ndim != 3 or history.shape[0] != b or history.shape[-1] != self.dim or ages.shape != history.shape[:2] or valid.shape != ages.shape or valid.dtype != torch.bool:
            raise ValueError('History descriptors, ages and boolean mask must align')
        if beta.shape != (b, k) or retrieval.shape != beta.shape or spectral.shape != (b, k, self.spectral_dim) or spatial.shape != (b, k, self.spatial_dim):
            raise ValueError('MSGV evidence must match named references')
        if mode not in ('memory', 'current-only'): raise ValueError('Unknown selector mode')
        for x in (current, references, beta, spectral, spatial, retrieval, history[valid], ages[valid]):
            if not torch.isfinite(x).all(): raise ValueError('Nonfinite selector input')
        if (ages[valid] <= 0).any() or (beta < 0).any() or (beta > 1).any():
            raise ValueError('History must be causal and MSGV scores must be in [0,1]')
        base = msgv_logits(beta)
        h = history if mode == 'memory' else current[:, None].expand_as(history)
        observed = torch.cat((current[:, None], h.masked_fill(~valid[..., None], 0)), 1)
        mask = torch.cat((torch.ones((b, 1), device=valid.device, dtype=torch.bool), valid), 1)
        a = torch.cat((ages.new_zeros((b, 1)), ages.masked_fill(~valid, 0)), 1)/6.
        tokens = self.project(observed)+self.age(torch.stack((a, torch.log1p(a)), -1))
        q = self.project(current)[:, None].expand(-1, k, -1); r = self.project(references)
        sc = spatial.sign()*torch.log1p(spatial.abs())
        evidence = self.evidence_norm(self.spectral_project(spectral)+self.spatial_project(sc))
        query = self.pair_query(torch.cat((q, r, q*r, q-r, evidence), -1))
        attention = torch.einsum('bkh,bsh->bks', query, self.key(tokens))/math.sqrt(self.hidden_dim)
        attention = attention.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        context = torch.einsum('bks,bsh->bkh', attention, self.value(tokens))
        stats = torch.stack((base.clamp(-32, 32)/8, retrieval.clamp(-128, 0)/32,
                             (base-base.max(1, keepdim=True).values).clamp(-64, 0)/8,
                             (retrieval-retrieval.max(1, keepdim=True).values).clamp(-64, 0)/8), -1).float()
        raw_metric = self.metric_features(current, history, ages, valid, references, mode)
        feature = torch.cat((q, r, context, q*r, q-r, context*r, context-q, evidence, stats, raw_metric), -1)
        delta = self.residual_bound*torch.tanh(self.output(self.trunk(feature)).squeeze(-1))
        delta = delta*valid.any(1)[:, None]
        output = {'scores': base+delta.double(), 'base_scores': base, 'delta': delta}
        if return_attention: output['attention'] = attention
        return output
