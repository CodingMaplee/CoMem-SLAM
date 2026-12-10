"""Current reads provenance-deduplicated structure before auxiliary coarse/fine matching."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


class StructuralGeoTransformer(nn.Module):
    def __init__(self, template, dim=128, bound=.1, read_scale_m=4.):
        super().__init__()
        self.frozen = copy.deepcopy(template).eval().requires_grad_(False)
        self.norm = nn.LayerNorm(dim)
        self.writer = nn.Sequential(nn.Linear(dim+5,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.writer[-1].weight);nn.init.zeros_(self.writer[-1].bias)
        self.query,self.key,self.value = (nn.Linear(dim,dim,bias=False) for _ in range(3))
        self.read_out = nn.Linear(dim,dim,bias=False);nn.init.zeros_(self.read_out.weight)
        self.fine_norm = nn.LayerNorm(template.out_proj.out_features)
        self.fine_out = nn.Linear(template.out_proj.out_features,dim,bias=False)
        nn.init.zeros_(self.fine_out.weight)
        self.bound,self.read_scale_m = float(bound),float(read_scale_m)

    def train(self,mode=True):
        super().train(mode);self.frozen.eval();return self

    def pool(self,slot,learned):
        mask=slot['mask'];x=slot['members']
        logits=self.writer(torch.cat([self.norm(x),slot['metadata']],-1)).squeeze(-1) if learned else x.new_zeros(mask.shape)
        weights=logits.masked_fill(~mask,-torch.inf).softmax(-1)
        return (weights[...,None]*x).sum(1)

    def residual(self,x,delta):
        d=torch.tanh(delta);d=d/d.norm(dim=-1,keepdim=True).clamp_min(1.)
        return x+self.bound*x.detach().norm(dim=-1,keepdim=True)*d

    def forward(self,source,reference,*,learned=True):
        c,f=source['coarse_features'],source['fine_features'];n=source['current_nodes']
        if source['coarse_slots'] is not None:
            cm=self.pool(source['coarse_slots'],learned)
            fm=self.pool(source['fine_slots'],learned)
            c=torch.cat([c[:n],cm]);f=torch.cat([f[:source['current_fine']],fm])
            if learned and n:
                logits=self.query(self.norm(c[:n]))@self.key(self.norm(cm)).T/math.sqrt(c.shape[-1])
                distance=torch.cdist(source['coarse_points'][:n],source['coarse_points'][n:]).square()
                logits=logits-distance/(2*self.read_scale_m**2)
                attention=torch.cat([logits,logits.new_zeros((n,1))],-1).softmax(-1)
                message=attention[:,:-1]@self.value(self.norm(cm))
                c=torch.cat([self.residual(c[:n],self.read_out(message)),cm])
        q,r=self.frozen(source['coarse_points'][None],reference['coarse_points'][None],c[None],reference['coarse_features'][None])
        q,r=q[0],r[0]
        rf=reference['fine_features']
        if learned:
            f=self.residual(f,self.fine_out(self.fine_norm(q))[source['fine_to_node']])
            rf=self.residual(rf,self.fine_out(self.fine_norm(r))[reference['fine_to_node']])
        return {'source_coarse':F.normalize(q,p=2,dim=0),'reference_coarse':F.normalize(r,p=2,dim=0),
                'source_fine':f,'reference_fine':rf}
