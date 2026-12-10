"""Training-only supervision of the references actually won by a scalar mixture."""
import numpy as np
import torch
from torch.nn import functional as F


def winning_intervals(pc, ph):
    """Intersect candidate-wise linear inequalities; return positive-width wins.

    Mixture probabilities are pc + g * (ph-pc). Identical lines use the same
    lowest-index tie rule as torch.argmax. Zero-width ties are not teachers.
    """
    slope = ph - pc
    intervals = []
    for j in range(len(pc)):
        offset, coef = pc[j]-pc, slope[j]-slope
        zero = coef == 0
        if np.any(zero & (offset < 0)) or np.any((zero & (offset == 0))[:j]):
            continue
        lo = max(0., np.max(-offset[coef > 0]/coef[coef > 0], initial=-np.inf))
        hi = min(1., np.min(-offset[coef < 0]/coef[coef < 0], initial=np.inf))
        if hi > lo and (pc+(lo+hi)/2*slope).argmax() == j:
            intervals.append((float(lo), float(hi), j))
    return sorted(intervals)


@torch.no_grad()
def mixture_interval_targets(output, labels, interior_fraction=.01):
    """Best reachable success tier, preserving all disconnected good intervals.

    Strict successes are preferred if reachable, otherwise main successes.
    No successful reachable reference => no interval supervision. If an
    attainable winner has unknown labels the query is ignored. Actual CURRENT
    cloud RTE/RRE are used, never historical localization success labels.
    An interior trim avoids stopping exactly on a wrong argmax tie boundary;
    adjacent acceptable intervals merge before trimming, including all-[0,1].
    """
    current, history = output['current_scores'], output['history_scores']
    if current.ndim != 2 or history.shape != current.shape:
        raise ValueError('Aligned batch-by-candidate branch scores required')
    if not 0 <= interior_fraction < .5:
        raise ValueError('Interior fraction must be in [0, .5)')
    if any(labels[k].shape != current.shape for k in ('known', 'rte', 'rre')):
        raise ValueError('Aligned actual-current reference labels required')
    if not torch.isfinite(current).all() or not torch.isfinite(history).all():
        raise ValueError('Finite branch logits required')
    known = labels['known'].detach().cpu().numpy().astype(bool)
    rte = labels['rte'].detach().double().cpu().numpy()
    rre = labels['rre'].detach().double().cpu().numpy()
    finite = np.isfinite(rte) & np.isfinite(rre) & (rte >= 0) & (rre >= 0)
    if np.any(known & ~finite):
        raise ValueError('Known outcomes need finite nonnegative registration errors')
    pc = current.detach().double().softmax(-1).cpu().numpy()
    ph = history.detach().double().softmax(-1).cpu().numpy()
    n, k = current.shape
    low, high = np.zeros((n, k)), np.ones((n, k))
    mask, active, valid = np.zeros((n, k), bool), np.zeros(n, bool), np.zeros(n, bool)
    best = np.zeros(n, np.int64)
    for i in range(n):
        wins = winning_intervals(pc[i], ph[i])
        ids = [j for _, _, j in wins]
        if not ids or not known[i, ids].all():
            continue
        valid[i] = True
        tier = np.where((rte[i] < 1) & (rre[i] < 2), 2,
                        np.where((rte[i] < 2) & (rre[i] < 5), 1, 0))
        best[i] = tier[ids].max()
        if best[i] == 0:
            continue
        allowed = []
        previous_allowed = False
        for lo, hi, j in wins:
            if tier[j] == best[i]:
                if previous_allowed and allowed and abs(allowed[-1][1]-lo) <= 1e-12:
                    allowed[-1][1] = hi
                else:
                    allowed.append([lo, hi])
                previous_allowed = True
            else:
                previous_allowed = False
        for j, (lo, hi) in enumerate(allowed):
            trim = (hi-lo)*interior_fraction
            low[i, j] = lo+trim if lo > 0 else 0
            high[i, j] = hi-trim if hi < 1 else 1
            mask[i, j] = True
        active[i] = not (len(allowed) == 1 and allowed[0] == [0., 1.])
    device = current.device
    return {key: torch.as_tensor(value, device=device) for key, value in
            [('low', low), ('high', high), ('mask', mask), ('active', active), ('valid', valid), ('best_tier', best)]}


def mixture_interval_loss(history_weight, targets):
    """Smooth-L1 logit distance to the nearest acceptable interval, not its mean."""
    if history_weight.ndim != 1 or targets['low'].shape[0] != len(history_weight):
        raise ValueError('One gate probability per query required')
    if not torch.isfinite(history_weight).all() or (history_weight < 0).any() or (history_weight > 1).any():
        raise ValueError('Finite gate probabilities in [0,1] required')
    active = targets['active']
    if not active.any():
        return history_weight.sum()*0
    gate = history_weight[active].double()
    eps = torch.finfo(gate.dtype).eps
    z = torch.logit(gate.clamp(eps, 1-eps))[:, None]
    low, high, mask = (targets[key][active] for key in ('low', 'high', 'mask'))
    # Infinite logit endpoints correctly leave allowed exact 0/1 unconstrained.
    lo, hi = torch.logit(low), torch.logit(high)
    distance = torch.maximum(torch.maximum(lo-z, z-hi), torch.zeros_like(z)).masked_fill(~mask, float('inf'))
    nearest = distance.min(1).values
    if not torch.isfinite(nearest).all():
        raise ValueError('Every active query needs a valid acceptable interval')
    return F.smooth_l1_loss(nearest, torch.zeros_like(nearest), reduction='mean')
