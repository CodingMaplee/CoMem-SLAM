"""Same neural architecture, with spatial context derived only from the current cloud.

Token subgroups within a voxel are not additional observations: age stays zero
and independent-observation support stays one, regardless of subgroup count.
"""
import numpy as np
import torch
from comem.experiments.structural_memory_v1 import partition,subset
from comem.runtime.geometry_budget import spatial_budget_indices


def current_slots(points,features,capacity,cell_m):
    x,f=points.numpy(),features.numpy()
    cells,inverse=np.unique(np.floor(x/cell_m).astype(np.int64),axis=0,return_inverse=True)
    centers=np.array([x[inverse==i].mean(0) for i in range(len(cells))])
    keep=spatial_budget_indices(centers,min(capacity,len(cells)),seed=42,cell_m=cell_m)
    members=np.zeros((len(keep),3,f.shape[-1]),np.float32)
    masks=np.zeros((len(keep),3),bool);meta=np.zeros((len(keep),3,5),np.float32)
    for out,i in enumerate(keep):
        ids=np.flatnonzero(inverse==i);mean=f[ids].mean(0)
        for j,part in enumerate(np.array_split(ids,3)):
            if not len(part):continue
            xx,ff=x[part].mean(0),f[part].mean(0)
            members[out,j]=ff;masks[out,j]=True
            cosine=np.dot(ff,mean)/(np.linalg.norm(ff)*np.linalg.norm(mean)+1e-8)
            meta[out,j]=[0.,np.linalg.norm(xx-centers[i])/cell_m,cosine,np.log(2.),1.]
    return torch.tensor(centers[keep],dtype=torch.float32),{
        'members':torch.from_numpy(members),'mask':torch.from_numpy(masks),'metadata':torch.from_numpy(meta)}


def build_current_control(current,reference,cfg):
    """Accept current/reference views only. No history, transform, age or label input."""
    source=subset(current,cfg['coarse_nodes']-cfg['history_coarse_nodes'],cfg['fine_points']-cfg['history_fine_points'])
    source.update(current_nodes=len(source['coarse_points']),current_fine=len(source['fine_points']))
    for level,budget,cell in [('coarse',cfg['history_coarse_nodes'],cfg['coarse_cell_m']),('fine',cfg['history_fine_points'],cfg['fine_cell_m'])]:
        p,slots=current_slots(current[level+'_points'],current[level+'_features'],budget,cell)
        pooled=(slots['members']*slots['mask'][...,None]).sum(1)/slots['mask'].sum(1,keepdim=True)
        source[level+'_points']=torch.cat([source[level+'_points'],p])
        source[level+'_features']=torch.cat([source[level+'_features'],pooled])
        source[level+'_slots']=slots
    ref=partition(subset(reference,cfg['reference_coarse_nodes'],cfg['reference_fine_points']),cfg['patch_points'])
    return partition(source,cfg['patch_points']),ref
