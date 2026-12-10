"""Remove each physical source's common readout BEFORE bounded activation."""
import math

import torch

from comem.models.temporal_geometry_v1 import TemporalGeometryAttention, NODE_KEYS
from misc.torch_utils import set_seed


def group_center_readout(readout, groups, valid):
    """Mean only valid alternatives. A common group offset is unidentifiable."""
    if not len(readout):return readout
    count=readout.new_zeros(int(groups.max())+1).scatter_add(0,groups,valid.to(readout.dtype))
    total=readout.new_zeros(len(count)).scatter_add(0,groups,readout*valid)
    return (readout-total[groups]/count[groups].clamp_min(1))*valid


class PreCenteredTemporalGeometryAttention(TemporalGeometryAttention):
    """Identical parameters/attention to V1; only the residual readout changes.

    The receiving competition helper still applies its original post-mass
    zero-mean half projection. Source groups use exact physical coordinates,
    never labels, candidate quality, or the reference match identity.
    """
    def forward(self,query,context):
        if set(query)!=NODE_KEYS or set(context)!=NODE_KEYS:
            raise ValueError('Only observation node fields are accepted')
        n,k=len(query['source']),len(context['source']);width=self.hidden//self.heads
        qh,ch=self.embedding(query['features']),self.embedding(context['features'])
        q=self.query(qh).reshape(n,self.heads,width)
        key=self.key(ch).reshape(k,self.heads,width)
        value=self.value(ch).reshape(k,self.heads,width)
        ds=torch.cdist(query['source'],context['source']);dr=torch.cdist(query['reference'],context['reference'])
        distance_delta=(ds-dr).abs()/self.radius
        same=query['observation'][:,None]==context['observation'][None]
        compatibility=torch.exp(-distance_delta.square())
        features=torch.stack((distance_delta.clamp_max(10),compatibility,
            torch.log1p((ds+dr)/2)/4,same.to(ds.dtype)),-1)
        edge=self.edge(features)
        logits=torch.einsum('nhd,khd->nhk',q,key)/math.sqrt(width)
        logits=logits+self.edge_bias(edge).permute(0,2,1)-distance_delta.square().clamp_max(20)[:,None]
        valid=((ds>=self.minimum_baseline)&(dr>=self.minimum_baseline)
            &query['valid'][:,None]&context['valid'][None])
        pair_logits=logits.mean(1)
        attention=logits.masked_fill(~valid[:,None],-torch.inf)
        weight=torch.cat((attention,attention.new_zeros((n,self.heads,1))),-1).softmax(-1)[...,:-1]
        edge_value=self.edge_value(edge).reshape(n,k,self.heads,width)
        message=torch.einsum('nhk,nkhd->nhd',weight,value[None]+edge_value).reshape(n,self.hidden)
        mass=weight.sum(-1).mean(1)
        support=(weight.mean(1)*compatibility).sum(-1)
        state=self.state(torch.cat((qh,message,mass[:,None],support[:,None]),-1))
        raw=self.residual(state).squeeze(-1)
        _,groups=torch.unique(query['source'],dim=0,return_inverse=True)
        centered=group_center_readout(raw,groups,query['valid'])
        delta=self.bound*torch.tanh(centered)*mass*query['valid']
        return dict(delta=delta,quality_logits=self.quality(state).squeeze(-1),pair_logits=pair_logits,
            pair_valid=valid,support=support,non_null_mass=mass,
            raw_readout=raw,centered_readout=centered)


def graph(cfg,device='cuda'):
    set_seed(cfg['seed'])
    model=PreCenteredTemporalGeometryAttention(**cfg['model']).to(device).eval()
    model.quality.requires_grad_(False)
    return model
