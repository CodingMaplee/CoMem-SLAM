"""Reference-specific temporal geometry; choose a reference and a pose source."""
import math
import torch
from torch import nn


class TemporalHypothesisSelectorV1(nn.Module):
    def __init__(self, spectral_dim=896, hidden_dim=64, heads=4, residual_bound=4., history_penalty=2.):
        super().__init__()
        if hidden_dim%heads or min(spectral_dim,hidden_dim,heads)<1 or residual_bound<=0 or history_penalty<=0:
            raise ValueError('Invalid temporal hypothesis architecture')
        self.spectral_dim,self.hidden_dim,self.heads=spectral_dim,hidden_dim,heads
        self.bound,self.history_penalty=residual_bound,history_penalty
        self.spectral=nn.Sequential(nn.LayerNorm(spectral_dim),nn.Linear(spectral_dim,hidden_dim),nn.GELU())
        self.spatial=nn.Linear(3,hidden_dim)
        self.stats=nn.Sequential(nn.Linear(4,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim))
        self.norm=nn.LayerNorm(hidden_dim);self.qkv=nn.Linear(hidden_dim,hidden_dim*3)
        self.attention_out=nn.Linear(hidden_dim,hidden_dim)
        self.trunk=nn.Sequential(nn.LayerNorm(hidden_dim*4),nn.Linear(hidden_dim*4,128),nn.GELU(),nn.Linear(128,64),nn.GELU())
        self.output=nn.Linear(64,1);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,beta,spectral,spatial,distance,ages,*,mode='memory'):
        if mode not in ('memory','distance-only','current-only','repeat-evidence'):raise ValueError('Unknown evidence intervention')
        if beta.ndim!=3 or beta.shape[1]!=4:raise ValueError('Expected batch,current+3history,candidates')
        b,v,k=beta.shape
        if spectral.shape!=(b,4,k,self.spectral_dim) or spatial.shape!=(b,4,k,3) or distance.shape!=beta.shape or ages.shape!=(b,3):raise ValueError('Misaligned temporal evidence')
        if any(not torch.isfinite(x).all() for x in (beta,spectral,spatial,distance,ages)) or (ages<=0).any() or (beta<0).any() or (beta>1).any():raise ValueError('Finite causal evidence required')
        observed_beta=beta;observed_spectral=spectral;observed_spatial=spatial;observed_distance=distance
        if mode!='memory':
            observed_beta=beta[:,:1].expand_as(beta);observed_spectral=spectral[:,:1].expand_as(spectral);observed_spatial=spatial[:,:1].expand_as(spatial)
            if mode!='distance-only':observed_distance=distance[:,:1].expand_as(distance)
        eps=torch.finfo(torch.float64).eps
        logits=torch.logit(observed_beta.double().clamp(eps,1-eps)).float()
        a=torch.cat((ages.new_zeros((b,1)),ages),1)/6.
        a=a[:,:,None].expand(b,4,k)
        stats=torch.stack((logits.clamp(-32,32)/8.,observed_distance.clamp(-128,0)/32.,a,torch.log1p(a)),dim=-1)
        token=self.spectral(observed_spectral)+self.spatial(observed_spatial.sign()*torch.log1p(observed_spatial.abs()))+self.stats(stats)
        token=self.norm(token.permute(0,2,1,3)).reshape(b*k,4,self.hidden_dim)
        q,key,value=self.qkv(token).chunk(3,-1)
        def split(x):return x.reshape(b*k,4,self.heads,self.hidden_dim//self.heads).transpose(1,2)
        q,key,value=split(q),split(key),split(value)
        attention=(q@key.transpose(-1,-2)/math.sqrt(self.hidden_dim//self.heads)).softmax(-1)
        context=(attention@value).transpose(1,2).reshape(b*k,4,self.hidden_dim)
        h=token+self.attention_out(context);current=h[:,:1].expand_as(h)
        delta=self.bound*torch.tanh(self.output(self.trunk(torch.cat((h,current,h-current,h*current),-1))).squeeze(-1))
        delta=delta.reshape(b,k,4).transpose(1,2)
        base=torch.logit(beta[:,:1].double().clamp(eps,1-eps)).expand(b,4,k).clone()
        base[:,1:]-=self.history_penalty
        valid=torch.ones_like(beta,dtype=torch.bool)
        if mode=='current-only':valid[:,1:]=False
        return {'scores':(base+delta.double()).masked_fill(~valid,-torch.inf),'base_scores':base,
            'delta':delta,'action_valid':valid}
