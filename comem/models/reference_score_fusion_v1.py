"""Independent current/history reference distributions with learned query fusion."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ReferenceScoreFusionV1(nn.Module):
    """Keep original current scores intact; calibrate history before late fusion.

    No poses or outcome labels enter this module. The history branch does not
    read current observations in memory mode. Both distributions refer to the
    same candidate pool; every chosen reference still uses current-cloud LGR.
    """
    def __init__(self, spectral_dim=896, hidden_dim=64, residual_bound=4., decay_seconds=4.):
        super().__init__()
        if min(spectral_dim, hidden_dim, residual_bound, decay_seconds) <= 0:
            raise ValueError('Positive model dimensions and bounds required')
        self.spectral_dim = spectral_dim
        self.bound, self.decay = residual_bound, decay_seconds
        self.spectral = nn.Sequential(nn.LayerNorm(spectral_dim), nn.Linear(spectral_dim, hidden_dim), nn.GELU())
        self.spatial = nn.Linear(3, hidden_dim)
        self.stats = nn.Sequential(nn.Linear(4, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self.history_trunk = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU())
        self.history_output = nn.Linear(64, 1)
        self.gate_trunk = nn.Sequential(nn.Linear(hidden_dim * 4 + 9, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU())
        self.gate_output = nn.Linear(64, 1)
        for layer in (self.history_output, self.gate_output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, beta, spectral, spatial, distance, ages, *, mode='memory', gate_override=None):
        if mode not in ('memory', 'distance-only', 'current-only', 'repeat-evidence'):
            raise ValueError('Unknown evidence mode')
        if beta.ndim != 3 or beta.shape[1] != 4 or beta.shape[2] < 2:
            raise ValueError('Expected current plus three histories and at least two references')
        b, _, k = beta.shape
        if spectral.shape != (b, 4, k, self.spectral_dim) or spatial.shape != (b, 4, k, 3) or distance.shape != beta.shape or ages.shape != (b, 3):
            raise ValueError('Misaligned temporal reference evidence')
        if any(not torch.isfinite(x).all() for x in (beta, spectral, spatial, distance, ages)) or (ages <= 0).any() or (beta < 0).any() or (beta > 1).any():
            raise ValueError('Finite causal observations required')
        observed_beta, observed_spectral, observed_spatial, observed_distance = beta, spectral, spatial, distance
        if mode != 'memory':
            observed_beta = beta[:, :1].expand_as(beta)
            observed_spectral = spectral[:, :1].expand_as(spectral)
            observed_spatial = spatial[:, :1].expand_as(spatial)
            if mode != 'distance-only':
                observed_distance = distance[:, :1].expand_as(distance)
        eps = torch.finfo(torch.float64).eps
        logits = torch.logit(observed_beta.double().clamp(eps, 1-eps))
        # Same fixed 4-second decay as the prior non-learned history baseline.
        weight = (-ages.double() / self.decay).softmax(1)
        age = torch.cat((ages.new_zeros((b, 1)), ages), 1)[:, :, None].expand(b, 4, k) / 6
        stats = torch.stack((logits.float().clamp(-32, 32) / 8,
                             observed_distance.clamp(-128, 0) / 32,
                             age, torch.log1p(age)), -1)
        token = self.norm(self.spectral(observed_spectral) +
                          self.spatial(observed_spatial.sign() * torch.log1p(observed_spatial.abs())) + self.stats(stats))
        current_token = token[:, 0]
        history_token = (token[:, 1:] * weight.float()[:, :, None, None]).sum(1)
        delta = self.bound * torch.tanh(self.history_output(self.history_trunk(history_token)).squeeze(-1))
        current_scores = logits[:, 0]
        history_raw_scores = (logits[:, 1:] * weight[:, :, None]).sum(1)
        history_scores = history_raw_scores + delta.double()
        lc, lh = current_scores.log_softmax(-1), history_scores.log_softmax(-1)
        pc, ph = lc.exp(), lh.exp()
        vc = (current_token * pc.float()[:, :, None]).sum(1)
        vh = (history_token * ph.float()[:, :, None]).sum(1)
        mid = torch.logaddexp(lc, lh) - math.log(2)
        entropy = lambda prob, logprob: -(prob * logprob).sum(-1) / math.log(k)
        topc, toph = pc.topk(2, -1).values, ph.topk(2, -1).values
        evidence = torch.stack((entropy(pc, lc), entropy(ph, lh), topc[:, 0], toph[:, 0],
                                topc[:, 0] - topc[:, 1], toph[:, 0] - toph[:, 1],
                                (pc * ph).sum(-1), (pc - ph).abs().sum(-1) / 2,
                                ((pc * (lc-mid)).sum(-1) + (ph * (lh-mid)).sum(-1)) / (2*math.log(2))), -1).float()
        gate_logit = self.gate_output(self.gate_trunk(torch.cat((vc, vh, vc-vh, vc*vh, evidence), -1))).squeeze(-1).double()
        gate = gate_logit.sigmoid()
        if gate_override is None:
            score = torch.logaddexp(lc + F.logsigmoid(-gate_logit)[:, None], lh + F.logsigmoid(gate_logit)[:, None])
        else:
            if not 0 <= gate_override <= 1:
                raise ValueError('Fusion weight must be in [0,1]')
            gate = gate.new_full((b,), gate_override)
            score = lc if gate_override == 0 else lh if gate_override == 1 else torch.logaddexp(lc + math.log1p(-gate_override), lh + math.log(gate_override))
        return {'scores': score, 'delta': delta, 'current_scores': current_scores,
                'history_raw_scores': history_raw_scores, 'history_scores': history_scores,
                'current_log_probability': lc, 'history_log_probability': lh,
                'history_weight': gate, 'history_decay_weights': weight}
