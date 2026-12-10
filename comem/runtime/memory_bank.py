"""Inference-only state storage with optimistic, once-per-observation commits."""

from dataclasses import dataclass, field
from threading import RLock
from uuid import uuid4

import torch
from torch import Tensor


class StaleObservationError(RuntimeError):
    """A frame was already committed, superseded, or invalidated by reset."""


@dataclass(frozen=True)
class MemoryKey:
    robot_id: str
    session_id: str
    model_version: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.robot_id, self.session_id, self.model_version)):
            raise ValueError("Robot, session and model version must be nonempty strings")


@dataclass(frozen=True)
class ObservationTicket:
    key: MemoryKey
    observation_id: str
    sequence_number: int
    revision: int
    bank_id: str
    previous_memory: Tensor | None


@dataclass
class _Entry:
    memory: Tensor | None = None
    revision: int = 0
    last_observation_id: str | None = None
    last_sequence_number: int | None = None
    seen_observation_ids: set[str] = field(default_factory=set)


class MemoryBank:
    """Detached runtime memory. Train recurrent windows using the adapter directly.

    sequence_number is a monotonic observation counter, not a candidate index.
    Reset explicitly across discontinuities. Ticket snapshots and stored states
    are cloned to prevent caller mutations from changing another observation.
    """

    def __init__(self, num_slots=16, dim=128, storage_device="cpu"):
        if min(num_slots, dim) <= 0:
            raise ValueError("Memory dimensions must be positive")
        self.num_slots, self.dim = num_slots, dim
        self.storage_device = torch.device(storage_device)
        self._entries = {}
        self._lock = RLock()
        self._bank_id = uuid4().hex

    def begin(self, key: MemoryKey, observation_id: str, sequence_number: int):
        if not isinstance(key, MemoryKey):
            raise TypeError("key must be a MemoryKey")
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("observation_id must be a nonempty string")
        if type(sequence_number) is not int or sequence_number < 0:
            raise ValueError("sequence_number must be a nonnegative integer")
        with self._lock:
            entry = self._entries.setdefault(key, _Entry())
            if (entry.last_sequence_number is not None
                    and sequence_number <= entry.last_sequence_number):
                raise StaleObservationError("Observation is already committed or out of order")
            if observation_id in entry.seen_observation_ids:
                raise StaleObservationError("Observation ID was already committed")
            previous = None if entry.memory is None else entry.memory.clone()
            return ObservationTicket(key, observation_id, sequence_number,
                                     entry.revision, self._bank_id, previous)

    def _entry_for(self, ticket):
        if ticket.bank_id != self._bank_id:
            raise StaleObservationError("Ticket belongs to a different memory bank")
        entry = self._entries.get(ticket.key)
        if entry is None:
            raise StaleObservationError("Unknown memory stream")
        return entry

    def assert_current(self, ticket):
        with self._lock:
            if self._entry_for(ticket).revision != ticket.revision:
                raise StaleObservationError("State changed after this observation began")

    def commit(self, ticket: ObservationTicket, next_memory: Tensor) -> bool:
        """Commit once; repeating the same ticket returns False without writing."""
        with self._lock:
            entry = self._entry_for(ticket)
            if (entry.revision == ticket.revision + 1
                    and entry.last_sequence_number == ticket.sequence_number
                    and entry.last_observation_id == ticket.observation_id):
                return False
            if entry.revision != ticket.revision:
                raise StaleObservationError("Stale observation cannot overwrite newer state")
            if next_memory.shape != (1, self.num_slots, self.dim):
                raise ValueError("Runtime state must have shape [1, slots, dim]")
            if not next_memory.is_floating_point() or not torch.isfinite(next_memory).all():
                raise ValueError("Runtime state must contain finite floating point values")
            entry.memory = next_memory.detach().to(self.storage_device).clone()
            entry.revision += 1
            entry.last_observation_id = ticket.observation_id
            entry.last_sequence_number = ticket.sequence_number
            entry.seen_observation_ids.add(ticket.observation_id)
            return True

    def snapshot(self, key: MemoryKey):
        """Return a detached copy and stream metadata for inspection."""
        with self._lock:
            entry = self._entries.get(key, _Entry())
            return {"memory": None if entry.memory is None else entry.memory.clone(),
                    "revision": entry.revision,
                    "last_observation_id": entry.last_observation_id,
                    "last_sequence_number": entry.last_sequence_number,
                    "observation_count": len(entry.seen_observation_ids)}

    def reset(self, key: MemoryKey):
        with self._lock:
            previous = self._entries.get(key, _Entry())
            self._entries[key] = _Entry(revision=previous.revision + 1)

    def reset_all(self):
        with self._lock:
            for key in list(self._entries):
                self.reset(key)
