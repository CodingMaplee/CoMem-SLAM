"""Single-query inference controller; no training labels enter this API."""

from dataclasses import dataclass
from uuid import uuid4

import torch
from torch import Tensor

from comem.models import CoarseMemoryAdapter
from .memory_bank import MemoryBank, MemoryKey, ObservationTicket


@dataclass(frozen=True)
class PreparedQuery:
    owner_id: str
    batch: dict
    shift_and_scale: Tensor | None
    local_features: dict
    global_descriptor: Tensor
    raw_coarse_features: Tensor
    enhanced_coarse_features: Tensor
    ticket: ObservationTicket | None
    next_memory: Tensor | None


class HOTFLocMemoryController:
    """Prepare once, predict any number of candidates, then commit once.

    This controller is inference-only and serves one query per call. The base
    model must already have its checkpoint strictly loaded. Training will use
    CoarseMemoryAdapter directly so recurrent gradients are not detached here.
    Use separate controllers/model instances for concurrent model execution.
    """

    def __init__(self, model, *, model_version: str,
                 adapter: CoarseMemoryAdapter | None = None,
                 bank: MemoryBank | None = None, enabled=False):
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("Supply a version identifying baseline and adapter weights")
        if len(model.depth_coarse) != 1:
            raise ValueError("Memory V1 supports exactly one coarse scale")
        self.model = model.eval().requires_grad_(False)
        self.adapter = adapter if adapter is not None else CoarseMemoryAdapter()
        parameter = next(model.parameters())
        self.adapter.to(device=parameter.device, dtype=parameter.dtype).eval()
        self.bank = bank if bank is not None else MemoryBank(
            num_slots=self.adapter.num_slots, dim=self.adapter.dim)
        if (self.bank.num_slots, self.bank.dim) != (self.adapter.num_slots, self.adapter.dim):
            raise ValueError("Adapter and memory bank dimensions must agree")
        self.enabled = bool(enabled)
        self.model_version = model_version
        self._owner_id = uuid4().hex

    @torch.no_grad()
    def prepare_query(self, query_batch: dict, *, key: MemoryKey,
                      observation_id: str, sequence_number: int,
                      shift_and_scale: Tensor | None = None) -> PreparedQuery:
        """Encode observations and propose an update without changing bank state."""
        if self.model.training or self.adapter.training:
            raise RuntimeError("Inference controller requires model and adapter in eval mode")
        if key.model_version != self.model_version:
            raise ValueError("Memory key does not identify this model version")
        if query_batch['octree'].batch_size != 1:
            raise ValueError("Prepare one robot observation at a time in memory V1")
        batch = {name: query_batch[name] for name in ('octree', 'points')}
        ticket = self.bank.begin(key, observation_id, sequence_number) if self.enabled else None
        encoded = self.model.hotformerloc_global(batch)
        coarse = self.model.coarse_feat_decoder[0](encoded['local'][self.model.depth_coarse[0]])
        features = coarse.unsqueeze(0)
        previous = None
        if ticket is not None and ticket.previous_memory is not None:
            previous = ticket.previous_memory.to(device=features.device, dtype=features.dtype)
        enhanced = self.adapter.read(features, previous, enabled=self.enabled)
        next_memory = self.adapter.write(features, previous) if self.enabled else None
        return PreparedQuery(self._owner_id, batch, shift_and_scale, encoded['local'],
                             encoded['global'], coarse, enhanced.squeeze(0), ticket, next_memory)

    def _validate_query(self, query):
        if query.owner_id != self._owner_id:
            raise ValueError("Query belongs to a different controller")
        if query.ticket is not None:
            self.bank.assert_current(query.ticket)

    @torch.no_grad()
    def predict_pair(self, query: PreparedQuery, reference_batch: dict, *,
                     reference_shift_and_scale: Tensor | None = None,
                     reference_local_features: dict | None = None):
        """Read the same prepared query for every candidate, without writing state."""
        self._validate_query(query)
        if reference_batch['octree'].batch_size != 1:
            raise ValueError("Predict one candidate at a time in memory V1")
        pair = {'anc_batch': query.batch,
                'pos_batch': {name: reference_batch[name] for name in ('octree', 'points')},
                'anc_shift_and_scale': query.shift_and_scale,
                'pos_shift_and_scale': reference_shift_and_scale,
                'anc_local_feats': query.local_features}
        if reference_local_features is not None:
            pair['pos_local_feats'] = reference_local_features

        def use_prepared_features(original):
            if original.shape != query.enhanced_coarse_features.shape:
                raise ValueError("Prepared features do not match current query nodes")
            return query.enhanced_coarse_features

        return self.model.predict_pair(
            pair, query_coarse_transform=use_prepared_features if self.enabled else None)

    def commit(self, query: PreparedQuery) -> bool:
        """Commit even when no candidate matched. A second commit is a no-op."""
        if query.owner_id != self._owner_id:
            raise ValueError("Query belongs to a different controller")
        if query.ticket is None:
            return False
        return self.bank.commit(query.ticket, query.next_memory)
