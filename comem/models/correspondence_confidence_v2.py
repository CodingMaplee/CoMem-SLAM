"""Point-pair confidence; inputs contain observations only, never pose labels."""

import torch
from torch import nn
from torch.nn import functional as F


class CorrespondenceConfidenceV2(nn.Module):
    def __init__(self, feature_dim=128, projection_dim=16, hidden_dim=32):
        super().__init__()
        self.feature_dim = feature_dim
        self.project = nn.Linear(feature_dim, projection_dim)
        self.head = nn.Sequential(nn.Linear(4*projection_dim+4, hidden_dim), nn.SiLU(),
                                  nn.Linear(hidden_dim, 1))
        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, source_features, reference_features, scores, ambiguity, age_seconds):
        n = len(scores)
        if source_features.shape != (n, self.feature_dim) or reference_features.shape != source_features.shape:
            raise ValueError('Expected aligned fine descriptor pairs')
        if ambiguity.shape != (n, 2) or scores.shape != (n,):
            raise ValueError('Expected one score and two observed ambiguity values per pair')
        age = torch.as_tensor(age_seconds, device=scores.device, dtype=scores.dtype)
        if age.numel() != 1 or not torch.isfinite(age).all() or age.item() < 0:
            raise ValueError('Causal finite history age required')
        if not all(torch.isfinite(t).all() for t in (source_features, reference_features, scores, ambiguity)):
            raise ValueError('Nonfinite observed confidence inputs')
        if (scores < 0).any():
            raise ValueError('Negative correspondence score')
        q = self.project(F.normalize(source_features, dim=-1))
        r = self.project(F.normalize(reference_features, dim=-1))
        observed = torch.cat([scores.clamp_min(1e-8).log()[:, None]/8., ambiguity,
                              torch.log1p(age).expand(n, 1)/4.], dim=-1)
        return self.head(torch.cat([q, r, (q-r).abs(), q*r, observed], -1)).squeeze(-1)
