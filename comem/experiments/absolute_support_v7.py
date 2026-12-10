"""Absolute GT support of the actual accepted physical correspondence evidence."""
import numpy as np
import torch

from comem.experiments import frame_evidence_v5 as f
from comem.runtime.joint_correspondence_evidence import _unique


def frame_loss(base, packed, log, original_groups, target, pose_pool, truth, radius=1.6, temperature=.02):
    # Observations and acceptance are identical to inference. Pose pool is unused:
    # the loss cannot improve by merely suppressing the most competitive negative.
    x, y, w = f.evidence_weights(base, packed, log)
    zero = log.sum()*0
    usable = [i for i,g in enumerate(original_groups[1:], 1) if (e := _unique(g)) is not None and len(e[0]) >= 3]
    if len(w) < 3 or (target > 0 and target not in usable):
        return zero, dict(bad=0, active_pairs=len(w), gt_support=0., eligible=False)
    fixed = 0.; support = 0
    for i,g in enumerate(original_groups):
        if i > 0 and i not in usable: continue
        e = _unique(g)
        if e is None: continue
        xx, yy, ww = e; rr = f.residuals(xx, yy, truth); support += int((rr < radius).sum())
        if i != target:
            fixed += float((np.maximum(1-(rr/radius)**2, 0)**2@ww)*(1 if i == 0 else 1/len(usable)))
    if support < 3:
        return zero, dict(bad=0, active_pairs=len(w), gt_support=0., eligible=False)
    rr = f.residuals(x, y, truth)
    k = torch.tensor(np.maximum(1-(rr/radius)**2, 0)**2, device=log.device, dtype=w.dtype)
    score = (w*k).sum()*(1 if target == 0 else 1/len(usable))+fixed
    mass = 1.+bool(usable)
    # A lower absolute loss mathematically requires a higher true-pose score.
    loss = -torch.log(score/mass+1e-6)
    return loss, dict(bad=0, active_pairs=len(w), gt_support=float(score.detach()),
        eligible=True, active_has_gt_support=bool((k > 0).any()))
