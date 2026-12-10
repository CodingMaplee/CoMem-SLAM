"""Observation-only fine-supervision sampling from frozen inference proposals."""
import hashlib

import numpy as np
import torch


def observed_loss_pairs(pairs, query_id, slot, count=16, seed=42):
    """Use the old deterministic index draw on the *actual* proposal list.

    Inputs contain proposal indices and scores, not labels, transforms, overlap
    or registration outcomes. Preserve their order after sampling. Shared old
    draw rule keeps patch source as the only changed training factor.
    """
    if set(pairs) != {'source', 'reference', 'scores'} or count < 1 or slot < 0:
        raise ValueError('Expected observed coarse proposal indices/scores and positive budget')
    length = len(pairs['source'])
    if not length or any(v.ndim != 1 or len(v) != length for v in pairs.values()):
        raise ValueError('Malformed proposal list')
    offset = int(hashlib.sha256((query_id + ':' + str(slot)).encode()).hexdigest()[:8], 16)
    ids = np.sort(np.random.default_rng(seed + offset).choice(length, min(count, length), replace=False))
    return {k: v[torch.as_tensor(ids, dtype=torch.long, device=v.device)].clone() for k, v in pairs.items()}
