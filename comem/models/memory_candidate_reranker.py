"""Neural temporal re-ranking, before any pair registration or GT-based evaluation."""

import torch
from torch import nn
from torch.nn import functional as F

from .coarse_memory_adapter import CoarseMemoryAdapter


class MemoryCandidateReranker(nn.Module):
    """Read causal observation features once, then score each candidate independently.

    This is a learned candidate ranker, not an accept/reject gate. Original
    MSGV evidence is the residual score baseline. Labels/poses never enter it.
    """

    def __init__(self, dim=128, num_slots=16, num_heads=4, hidden_dim=128):
        super().__init__()
        self.memory = CoarseMemoryAdapter(dim, num_slots, num_heads, hidden_dim=2*dim)
        self.query_norm = nn.LayerNorm(dim)
        self.reference_norm = nn.LayerNorm(dim)
        self.pair_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.score_head = nn.Sequential(nn.LayerNorm(4*dim+4), nn.Linear(4*dim+4, hidden_dim),
                                        nn.GELU(), nn.Linear(hidden_dim, 1))
        # The untrained ranker preserves original MSGV ordering exactly.
        nn.init.zeros_(self.score_head[-1].weight)
        nn.init.zeros_(self.score_head[-1].bias)

    def encode_query(self, features, history, mode='memory'):
        if features.ndim != 2:
            raise ValueError('Query features must be [nodes, channels]')
        if mode not in ('memory', 'current-only', 'empty'):
            raise ValueError('Unknown history mode')
        memory = None
        observations = [features]*len(history) if mode == 'current-only' else history
        if mode != 'empty':
            for observation in observations:
                memory = self.memory.write(observation.unsqueeze(0), memory)
        return self.memory.read(features.unsqueeze(0), memory)

    def score_candidates(self, enhanced, reference_features, reference_mask,
                         query_global, reference_globals, msgv_scores):
        k = len(reference_features)
        if k == 0 or reference_mask.shape != reference_features.shape[:2]:
            raise ValueError('Candidate features/masks must be nonempty and aligned')
        if reference_mask.all(dim=1).any():
            raise ValueError('Each candidate needs at least one node')
        query = self.query_norm(enhanced).expand(k, -1, -1)
        reference = self.reference_norm(reference_features)
        context, _ = self.pair_attention(query, reference, reference,
                                         key_padding_mask=reference_mask, need_weights=False)
        pooled = torch.cat((query, context, query-context, query*context), dim=-1).mean(dim=1)
        similarities = torch.bmm(F.normalize(query, dim=-1), F.normalize(reference, dim=-1).transpose(1,2))
        similarities = similarities.masked_fill(reference_mask[:,None], -2.)
        best = similarities.max(dim=-1).values
        cosine = F.cosine_similarity(query_global.unsqueeze(0), reference_globals, dim=-1)
        stats = torch.stack((cosine, best.mean(dim=1), best.max(dim=1).values, msgv_scores), dim=-1)
        delta = self.score_head(torch.cat((pooled,stats),dim=-1)).squeeze(-1)
        return torch.logit(msgv_scores.clamp(1e-6,1-1e-6)) + delta

    def forward(self, features, history, reference_features, reference_mask,
                query_global, reference_globals, msgv_scores, *, mode='memory'):
        enhanced = self.encode_query(features, history, mode)
        return self.score_candidates(enhanced, reference_features, reference_mask,
                                     query_global, reference_globals, msgv_scores)
