"""Only replace V5's easiest strict positive by the GT TRAINING loss anchor.

The input observations, negative-pose set, weights, mass, kernel, temperature,
support guard and inference are identical. No GT pose is an inference candidate.
"""
import numpy as np
import torch
from torch.nn import functional as F

from comem.experiments import frame_evidence_v5 as old
from comem.evaluation.temporal_alignment import pose_errors
from comem.runtime.joint_correspondence_evidence import _unique


def frame_loss(base, packed, log, original_groups, target, pose_pool, truth, radius=1.6, temperature=.02):
    x, y, w = old.evidence_weights(base, packed, log)
    poses = [np.asarray(t) for t in pose_pool]+[np.asarray(truth)]
    errors = [pose_errors(t, truth) for t in pose_pool]
    bad = [i for i, e in enumerate(errors) if not (e['rte'] < 1 and e['rre'] < 2)]
    zero = log.sum()*0
    support = sum(int((old.residuals(g['source'], g['reference'], truth) < radius).sum()) for g in original_groups)
    if not bad or len(w) < 3 or support < 3:
        return zero, dict(bad=len(bad), active_pairs=len(w), geometric_support=support)
    usable = [i for i, g in enumerate(original_groups[1:], 1) if (e := _unique(g)) is not None and len(e[0]) >= 3]
    if target > 0 and target not in usable:
        return zero, dict(bad=len(bad), active_pairs=len(w), unusable_history=True)
    fixed = np.zeros(len(poses)); mass = 1 if target == 0 else 1/len(usable)
    for i, g in enumerate(original_groups):
        if i == target or (i > 0 and i not in usable): continue
        e = _unique(g)
        if e is not None:
            xx, yy, ww = e
            fixed += old.kernel(xx, yy, poses, radius)@ww*(1 if i == 0 else 1/len(usable))
    values = torch.tensor(old.kernel(x, y, poses, radius), device=log.device, dtype=w.dtype)@w*mass
    values = values+torch.tensor(fixed, device=log.device, dtype=w.dtype)
    # The single intentional change: no max over threshold-qualified positives.
    positive = values[-1]; negative = values[bad].max()
    return F.softplus((negative-positive)/temperature), dict(bad=len(bad), active_pairs=len(w),
        positive=float(positive.detach()), negative=float(negative.detach()))
