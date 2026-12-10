"""History/map local matching only; original current evidence is never an input."""
import math

import torch
from torch import nn

from comem.models.local_fine_interaction_v1 import BoundedPatchAttention


class GeometricPatchAttention(BoundedPatchAttention):
    def __init__(self, dim=128, hidden_dim=64, heads=4, residual_bound=.1, scale_m=3.):
        super().__init__(dim, hidden_dim, heads, residual_bound)
        if scale_m <= 0:
            raise ValueError('Positive local geometric scale required')
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale_m)))

    def forward(self, features, points, masks):
        b,n,_ = features.shape
        d = self.query.out_features//self.heads
        split = lambda x:x.reshape(b,-1,self.heads,d).transpose(1,2)
        norm = self.norm(features)
        q,k,v = [split(projection(norm)) for projection in (self.query,self.key,self.value)]
        distance = torch.cdist(points,points).square()
        logits = q@k.transpose(-1,-2)/math.sqrt(d)
        logits = logits-distance[:,None]/(2*self.log_scale.exp().square().clamp_min(.01))
        logits = logits.masked_fill(~masks[:,None,None,:],-torch.inf)
        weights = torch.cat([logits,logits.new_zeros((b,self.heads,n,1))],-1).softmax(-1)[...,:-1]
        message = (weights@v).transpose(1,2).reshape(b,n,-1)
        direction = torch.tanh(self.output(message))
        direction = direction/direction.norm(dim=-1,keepdim=True).clamp_min(1.)
        return features+self.bound*features.detach().norm(dim=-1,keepdim=True)*direction*masks[...,None]


class IndependentStructureBranchV1(nn.Module):
    """Geometric local self interaction, then simultaneous history/map cross.

The bank is fixed and provenance-deduplicated, not a learned writer. Only this
auxiliary branch's descriptors change. The caller must keep current and fixed
nonlearned structure correspondences independently immutable.
    """
    def __init__(self,dim=128,hidden_dim=64,heads=4,residual_bound=.1,scale_m=3.):
        super().__init__()
        self.self_attention = GeometricPatchAttention(dim,hidden_dim,heads,residual_bound,scale_m)
        self.cross_attention = BoundedPatchAttention(dim,hidden_dim,heads,residual_bound)

    def forward(self,query_features,reference_features,query_points,reference_points,
                query_masks,reference_masks):
        for f,x,m in [(query_features,query_points,query_masks),(reference_features,reference_points,reference_masks)]:
            if f.ndim!=3 or x.shape!=(*f.shape[:2],3) or m.shape!=f.shape[:2] or m.dtype!=torch.bool:
                raise ValueError('Expected paired feature/point/mask patches')
        q = self.self_attention(query_features,query_points,query_masks)
        r = self.self_attention(reference_features,reference_points,reference_masks)
        return (self.cross_attention(q,r,query_masks,reference_masks),
                self.cross_attention(r,q,reference_masks,query_masks))
