"""Current/map-conditioned support score, including singleton memory nodes."""
import torch
from torch import nn


class StructureRetention(nn.Module):
    def __init__(self,dim=128,hidden=32):
        super().__init__()
        self.norm=nn.LayerNorm(dim)
        self.query=nn.Linear(dim,hidden,bias=False)
        self.key=nn.Linear(dim,hidden,bias=False)
        self.value=nn.Linear(dim,hidden,bias=False)
        self.head=nn.Sequential(nn.Linear(2*dim+hidden+8,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,candidates):
        f=self.norm(candidates['features']);near=self.norm(candidates['near_current_features']);reference=self.norm(candidates['reference_features'])
        affinity=self.query(f)@self.key(reference).T/(self.query.out_features**.5)
        message=affinity.softmax(-1)@self.value(reference)
        return self.head(torch.cat([f,near,message,candidates['metadata']],-1)).squeeze(-1)


def support_loss(logits,targets):
    if logits.shape!=targets.shape or targets.dtype!=torch.bool or not len(targets):
        raise ValueError('Expected nonempty node support labels')
    losses=nn.functional.binary_cross_entropy_with_logits(logits,targets.float(),reduction='none')
    groups=[losses[mask].mean() for mask in (targets,~targets) if mask.any()]
    return torch.stack(groups).mean()
