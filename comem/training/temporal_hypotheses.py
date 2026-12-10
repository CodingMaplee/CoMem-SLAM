"""Supervise each pose hypothesis by its CURRENT-query pose error."""
import torch
from torch.nn import functional as F


def hypothesis_loss(output,labels,cfg):
    valid=labels['known'] & output['action_valid'];positive=labels['success'] & valid;negative=~labels['success'] & valid
    s=output['scores'].flatten(1);p=positive.flatten(1);n=negative.flatten(1)
    informative=p.any(1)&n.any(1)
    zero=output['delta'].sum()*0
    if informative.any():
        a=s[informative];task=F.softplus(torch.logsumexp(a.masked_fill(~n[informative],-torch.inf),1)-a.masked_fill(~p[informative],-torch.inf).max(1).values).mean()
    else:task=zero
    strict=(labels['rte']<1)&(labels['rre']<2)&positive;ordinary=positive & ~strict
    sp,op=strict.flatten(1),ordinary.flatten(1);quality_mask=sp.any(1)&op.any(1)
    if quality_mask.any():
        a=s[quality_mask];quality=F.softplus(torch.logsumexp(a.masked_fill(~op[quality_mask],-torch.inf),1)-a.masked_fill(~sp[quality_mask],-torch.inf).max(1).values).mean()
    else:quality=zero
    calibration=F.binary_cross_entropy_with_logits(output['scores'][valid],labels['success'][valid].double()) if valid.any() else zero
    base=output['base_scores'][:,0];original=base.argmax(1);ids=torch.arange(len(base),device=base.device)
    preserve=positive[ids,0,original]
    if preserve.any():
        teacher=base[preserve].softmax(-1).detach();student=torch.logsumexp(output['scores'][preserve],1).log_softmax(-1)
        distill=(teacher*(teacher.clamp_min(1e-30).log()-student)).sum(-1).mean()
    else:distill=zero
    residual=output['delta'][output['action_valid']].square().mean()
    total=task+cfg['quality_weight']*quality+cfg['calibration_weight']*calibration+cfg['distillation_weight']*distill+cfg['residual_weight']*residual
    return total,{'ranking':task,'quality':quality,'calibration':calibration,'distillation':distill,'residual':residual}
