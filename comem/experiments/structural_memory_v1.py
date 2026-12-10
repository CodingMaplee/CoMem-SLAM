"""Observation construction and matching; supervision is constructed separately."""
import numpy as np
import torch
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.runtime.structural_memory_v1 import structure_from_history
from comem.experiments.geotransformer_memory import matching_scores,patch_batch
from geotransformer.modules.geotransformer import SuperPointMatching
from misc.poses import invert_pose


def slots_to_torch(slot):
    return {k:torch.from_numpy(getattr(slot,k)) for k in ('members','mask','metadata')}


def partition(view,limit):
    x,nodes=view['fine_points'],view['coarse_points']
    d=torch.cdist(nodes,x).square();parent=d.argmin(0)
    node_mask=torch.bincount(parent,minlength=len(nodes))>0
    allowed=parent[None]==torch.arange(len(nodes))[:,None]
    ix=d.masked_fill(~allowed,1e12).topk(min(limit,len(x)),dim=1,largest=False).indices
    mask=allowed.gather(1,ix);ix=ix.masked_fill(~mask,len(x))
    padded=torch.cat([x,torch.zeros_like(x[:1])])
    view.update(fine_to_node=parent,node_masks=node_mask,knn_indices=ix,knn_masks=mask,knn_points=padded[ix])
    return view


def subset(cloud,nc,nf):
    v={}
    for level,num in [('coarse',nc),('fine',nf)]:
        ids=spatial_budget_indices(cloud[level+'_points'].numpy(),min(num,len(cloud[level+'_points'])),seed=42)
        for k in ('points','features'):v[level+'_'+k]=cloud[level+'_'+k][ids].clone()
    return v


def build_arm(observed,cfg,arm,*,stress=None):
    histories=list(observed['histories'])
    if not histories:raise ValueError('Pilot needs stored current view; no-history production fallback remains original')
    current={k:v.clone() for k,v in histories[0]['current-only']['source'].items()}
    if stress=='current-occlusion':
        for level in ('coarse','fine'):
            keep=current[level+'_points'][:,0]>=current['fine_points'][:,0].median()
            for key in ('points','features'):current[level+'_'+key]=current[level+'_'+key][keep]
    if stress=='repeat-observation':histories=histories+histories
    if stress=='biased-history-alignment':
        import copy
        histories=copy.deepcopy(histories);oldest=max(range(len(histories)),key=lambda i:histories[i]['age_seconds'])
        angle=np.deg2rad(cfg['stress_rotation_deg']);t=np.eye(4);t[:2,:2]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]];t[0,3]=cfg['stress_translation_m']
        h=histories[oldest];h['memory']['estimated_source_to_current']=torch.tensor(t,dtype=torch.float32)@h['memory']['estimated_source_to_current']
    reference=partition(subset(observed['reference'],cfg['reference_coarse_nodes'],cfg['reference_fine_points']),cfg['patch_points'])
    if arm=='current-budget':
        source=subset(current,cfg['coarse_nodes'],cfg['fine_points']);source.update(current_nodes=len(source['coarse_points']),current_fine=len(source['fine_points']),coarse_slots=None,fine_slots=None)
    else:
        source=subset(current,cfg['coarse_nodes']-cfg['history_coarse_nodes'],cfg['fine_points']-cfg['history_fine_points'])
        source.update(current_nodes=len(source['coarse_points']),current_fine=len(source['fine_points']),coarse_slots=None,fine_slots=None)
        for level,budget,cell in [('coarse',cfg['history_coarse_nodes'],cfg['coarse_cell_m']),('fine',cfg['history_fine_points'],cfg['fine_cell_m'])]:
            if arm=='history-concat':
                xx=[];ff=[]
                for h in histories:
                    native=h['memory']['source'];t=h['memory']['estimated_source_to_current'];x=native[level+'_points']@t[:3,:3].T+t[:3,3]
                    xx.append(x);ff.append(native[level+'_features'])
                x,f=torch.cat(xx),torch.cat(ff);ids=spatial_budget_indices(x.numpy(),min(budget,len(x)),seed=42)
                x,f=x[ids],f[ids]
            else:
                slots=structure_from_history(histories,level,budget,cell);x=torch.from_numpy(slots.points)
                st=slots_to_torch(slots);f=(st['members']*st['mask'][...,None]).sum(1)/st['mask'].sum(1,keepdim=True)
                source[level+'_slots']=st
            source[level+'_points']=torch.cat([source[level+'_points'],x]);source[level+'_features']=torch.cat([source[level+'_features'],f])
    return partition(source,cfg['patch_points']),reference


def move(value,device):
    if isinstance(value,torch.Tensor):return value.to(device)
    if isinstance(value,dict):return {k:move(v,device) for k,v in value.items()}
    return value


@torch.no_grad()
def pairs(base,output,source,reference,count):
    q,r,s=SuperPointMatching(count,base.coarse_matching.dual_normalization)(output['source_coarse'],output['reference_coarse'],source['node_masks'],reference['node_masks'])
    return {'source':q,'reference':r,'scores':s}


@torch.no_grad()
def predict(base,model,source,reference,count,learned):
    out=model(source,reference,learned=learned);pp=pairs(base,out,source,reference,count)
    patches=patch_batch(source,reference,pp,device=source['fine_points'].device)
    scores=matching_scores(base,out,patches);solver=base.fine_matching
    result=solver(*[patches[k] for k in ('query_points','reference_points','query_masks','reference_masks')],scores if solver.use_dustbin else scores[:,:-1,:-1],pp['scores'])
    # The pinned registrar reports reference->source; invert once to source->reference.
    return {'id':'structural-auxiliary','source':result[0].cpu().numpy().astype(float),'reference':result[1].cpu().numpy().astype(float),
            'scores':result[2].cpu().numpy().astype(float),'estimated':invert_pose(result[3]).cpu().numpy().astype(float)}
