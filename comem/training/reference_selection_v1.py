"""Direct-current registration outcomes supervise reference selection only."""
import torch
from torch.nn import functional as F


def reference_selection_loss(output, labels, cfg):
    scores=output['scores'];known=labels['known'];good=labels['success']&known
    if scores.shape!=known.shape or good.ndim!=2:raise ValueError('Reference labels must be batch by candidates')
    bad=known&~good;strict=good&(labels['rte']<1)&(labels['rre']<2)
    zero=output['delta'].sum()*0
    values={k:[] for k in ('ranking','top1','quality')}
    for i in range(len(scores)):
        p,n=scores[i][good[i]],scores[i][bad[i]]
        if len(p) and len(n):
            values['ranking'].append(F.softplus(torch.logsumexp(n,0)-torch.logsumexp(p,0)))
            values['top1'].append(F.softplus(n.max()-p.max()+cfg['margin']))
        a,b=scores[i][strict[i]],scores[i][good[i]&~strict[i]]
        if len(a) and len(b):values['quality'].append(F.softplus(torch.logsumexp(b,0)-torch.logsumexp(a,0)))
    parts={k:torch.stack(v).mean() if v else zero for k,v in values.items()}
    parts['residual']=output['delta'].square().mean()
    total=parts['ranking']+sum(cfg[k+'_weight']*parts[k] for k in ('top1','quality','residual'))
    return total,parts
