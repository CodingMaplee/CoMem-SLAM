"""Observation-only candidate supplementation preserving the current prefix."""


def preserved_history_pool(current_order, history_orders_newest_first, *, base_k=20,
                           total_k=40, history_k=20):
    """Round-robin history ranks, then fill from current ranking; no score/pose labels."""
    current = list(current_order)
    histories = [list(order)[:history_k] for order in history_orders_newest_first]
    if not 0 < base_k <= total_k <= len(current) or history_k < 0:
        raise ValueError('Invalid candidate budgets')
    if len(set(current)) != len(current):
        raise ValueError('Current ranking must contain unique reference identities')
    gallery = set(current)
    if any(len(set(h)) != len(h) or not set(h) <= gallery for h in histories):
        raise ValueError('Historical rankings must be unique subsets of the same gallery')
    candidates = current[:base_k]
    origins = [{'source': 'current-prefix', 'rank': i+1} for i in range(base_k)]
    seen = set(candidates)
    for rank in range(history_k):
        for slot, order in enumerate(histories):
            if len(candidates) == total_k:
                break
            if rank >= len(order) or order[rank] in seen:
                continue
            ref = order[rank]
            seen.add(ref); candidates.append(ref)
            origins.append({'source': 'history', 'newest_first_slot': slot, 'rank': rank+1})
        if len(candidates) == total_k:
            break
    for rank, ref in enumerate(current):
        if len(candidates) == total_k:
            break
        if ref not in seen:
            candidates.append(ref); seen.add(ref)
            origins.append({'source': 'current-fallback', 'rank': rank+1})
    assert candidates[:base_k] == current[:base_k] and len(candidates) == total_k
    return candidates, origins
