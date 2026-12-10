"""Separate true-pair and unmatched OT supervision; keep negative-only queries."""
import torch


def fine_terms(log_scores,labels):
    if log_scores.shape!=labels.shape or labels.ndim!=3 or labels.dtype!=torch.bool or not labels.any():
        raise ValueError('Expected nonempty batched fine correspondence labels')
    if labels[:,-1,-1].any() or not torch.isfinite(log_scores[labels]).all():
        raise ValueError('Invalid dustbin corner or nonfinite supervised score')
    positive=labels.clone();positive[:,-1,:]=False;positive[:,:,-1]=False
    unmatched=labels&~positive
    p=-log_scores[positive].mean() if positive.any() else None
    u=-log_scores[unmatched].mean() if unmatched.any() else None
    groups=[value for value in (p,u) if value is not None]
    balanced=torch.stack(groups).mean()
    return {'original':-log_scores[labels].mean(),'balanced':balanced,'positive':p,'unmatched':u,
            'positive_count':int(positive.sum()),'unmatched_count':int(unmatched.sum())}
