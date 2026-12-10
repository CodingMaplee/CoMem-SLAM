"""Causal feature memory, independent of point coordinates and registration labels."""

import torch
from torch import Tensor, nn


class CoarseMemoryAdapter(nn.Module):
    """Read previous state and write current observations in separate, pure calls.

    Features are [B, N, C]; state is [B, M, C]. Padding masks use True for
    padding, as in torch.nn.MultiheadAttention. Runtime state belongs to the
    caller, so one module can serve several robots without mixing histories.
    """

    def __init__(self, dim=128, num_slots=16, num_heads=4, hidden_dim=256,
                 initial_gate=0.01):
        super().__init__()
        if min(dim, num_slots, num_heads, hidden_dim) <= 0 or dim % num_heads:
            raise ValueError("Use positive dimensions with dim divisible by num_heads")
        self.dim = dim
        self.num_slots = num_slots
        self.initial_slots = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        self.feature_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.read_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.write_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim),
                                 nn.GELU(), nn.Linear(hidden_dim, dim))
        self.write_gru = nn.GRUCell(dim, dim)
        self.gate = nn.Parameter(torch.tensor(float(initial_gate)))

    def _validate(self, features, memory, padding_mask):
        if features.ndim != 3 or features.shape[-1] != self.dim:
            raise ValueError(f"features must have shape [B, N, {self.dim}]")
        if not features.is_floating_point() or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("features must be floating point with nonempty batch and nodes")
        if memory is not None:
            if memory.shape != (features.shape[0], self.num_slots, self.dim):
                raise ValueError("memory shape does not match batch, slots and feature dimension")
            if memory.device != features.device or memory.dtype != features.dtype:
                raise ValueError("memory and features must have the same device and dtype")
        if padding_mask is not None:
            if padding_mask.shape != features.shape[:2] or padding_mask.dtype != torch.bool:
                raise ValueError("padding_mask must be bool [B, N]")
            if padding_mask.device != features.device:
                raise ValueError("padding_mask and features must be on the same device")
            if padding_mask.all(dim=1).any():
                raise ValueError("Each observation needs at least one unmasked node")

    def read(self, features: Tensor, memory: Tensor | None,
             padding_mask: Tensor | None = None, *, enabled=True) -> Tensor:
        self._validate(features, memory, padding_mask)
        if memory is None or not enabled:
            return features
        normalized_memory = self.memory_norm(memory)
        context, _ = self.read_attention(
            self.feature_norm(features), normalized_memory, normalized_memory,
            need_weights=False)
        delta = context + self.ffn(context)
        if padding_mask is not None:
            delta = delta.masked_fill(padding_mask.unsqueeze(-1), 0)
        return features + torch.tanh(self.gate) * delta

    def write(self, features: Tensor, memory: Tensor | None,
              padding_mask: Tensor | None = None) -> Tensor:
        self._validate(features, memory, padding_mask)
        if memory is None:
            memory = self.initial_slots.unsqueeze(0).expand(features.shape[0], -1, -1)
        normalized_features = self.feature_norm(features)
        context, _ = self.write_attention(
            self.memory_norm(memory), normalized_features, normalized_features,
            key_padding_mask=padding_mask, need_weights=False)
        return self.write_gru(context.reshape(-1, self.dim),
                              memory.reshape(-1, self.dim)).reshape_as(memory)

    def forward(self, features, memory=None, padding_mask=None, *, enabled=True):
        """Only read; writing is deliberately an explicit operation."""
        return self.read(features, memory, padding_mask, enabled=enabled)
