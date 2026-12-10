"""Fixed sparse history banks and an observation-only supplementary matcher."""
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from comem.experiments.geotransformer_memory import patch_batch,matching_scores,tensor_fingerprint
from comem.experiments.structural_memory_v1 import partition,move
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.runtime.structural_memory_v1 import structure_from_history,StructuralMemory
from comem.runtime.joint_correspondence_evidence import fuse_correspondence_evidence
from comem.training.fine_memory import fine_labels
from comem.training.balanced_fine_v1 import fine_terms
from geotransformer.modules.geotransformer import SuperPointMatching
from geotransformer.modules.ops import index_select
from misc.poses import invert_pose


INPUT_KEYS=('query_features','reference_features','query_points','reference_points','query_masks','reference_masks')


def _pool(slots):
    mask=torch.from_numpy(slots.mask)
    features=(torch.from_numpy(slots.members)*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
    return {'points':torch.from_numpy(slots.points),'features':features,'support':mask.sum(1),
            'member_masks':mask,'metadata':torch.from_numpy(slots.metadata)}


def bank_views(observed,cfg,*,repeat_observation=False):
    histories=list(observed['histories'])
    if not histories:return None
    if repeat_observation:histories+=histories
    # Repeated-current is a content control. One current observation ID is
    # written once, so repeated writes cannot manufacture independent support.
    current=histories[0]['current-only']['source']
    banks={mode:{} for mode in ('memory','repeat-current')}
    for level,cap,cell in [('coarse',cfg['coarse_nodes'],cfg['coarse_cell_m']),
                           ('fine',cfg['fine_points'],cfg['fine_cell_m'])]:
        real=structure_from_history(histories,level,cap,cell)
        mem=StructuralMemory(cell,cap)
        # Positive age is the control's time label; content/coordinate frame is
        # current. This is not represented as a real historical acquisition.
        for h in histories:
            mem.write(observed['id'],current[level+'_points'].numpy(),current[level+'_features'].numpy(),
                      np.eye(4),max(x['age_seconds'] for x in histories))
        repeated=mem.read(np.eye(4))
        slots={'memory':_pool(real),'repeat-current':_pool(repeated)}
        count=min(cap,*[len(s['points']) for s in slots.values()])
        for mode,slot in slots.items():
            ids=spatial_budget_indices(slot['points'].numpy(),count,seed=42,cell_m=cell)
            banks[mode][level+'_points']=slot['points'][ids].clone()
            banks[mode][level+'_features']=slot['features'][ids].clone()
            banks[mode][level+'_support']=slot['support'][ids].clone()
    reference=copy.deepcopy(observed['reference'])
    for mode,source in banks.items():
        partition(source,cfg['patch_points'])
        source['mode']=mode
    return banks,reference


def patch_inputs(source,reference,pairs,device='cuda'):
    patches=patch_batch(source,reference,pairs,device=device)
    qf,rf=source['fine_features'].to(device),reference['fine_features'].to(device)
    q=index_select(torch.cat([qf,torch.zeros_like(qf[:1])]),patches['query_indices'],dim=0)
    r=index_select(torch.cat([rf,torch.zeros_like(rf[:1])]),patches['reference_indices'],dim=0)
    return {**patches,'query_features':q,'reference_features':r}


def scores_for(base,model,source,reference,pairs,*,learned=True):
    patches=patch_inputs(source,reference,pairs)
    values={k:patches[k] for k in INPUT_KEYS}
    if learned:q,r=model(**values)
    else:q,r=values['query_features'],values['reference_features']
    logits=torch.einsum('bnd,bmd->bnm',q,r)/q.shape[-1]**.5
    return base.optimal_transport(logits,values['query_masks'],values['reference_masks']),patches


@torch.no_grad()
def frozen_pairs(base,source,reference,count):
    s,r=move(source,'cuda'),move(reference,'cuda')
    qf,rf=base.coarse_feat_refiner[0](s['coarse_points'][None],r['coarse_points'][None],
                                    s['coarse_features'][None],r['coarse_features'][None])
    q,r,scores=SuperPointMatching(count,base.coarse_matching.dual_normalization)(
        F.normalize(qf,p=2,dim=1)[0],F.normalize(rf,p=2,dim=1)[0],s['node_masks'],r['node_masks'])
    return {k:v.cpu() for k,v in dict(source=q,reference=r,scores=scores).items()}


@torch.no_grad()
def predict(base,model,sample,mode,*,learned=True):
    item=sample['banks'][mode]
    scores,patches=scores_for(base,model,item['source'],sample['reference'],item['pairs'],learned=learned)
    result=base.fine_matching(*[patches[k] for k in ('query_points','reference_points','query_masks','reference_masks')],
        scores if base.fine_matching.use_dustbin else scores[:,:-1,:-1],item['pairs']['scores'].cuda())
    return dict(id='learned-structure',source=result[0].cpu().numpy().astype(np.float64),
        reference=result[1].cpu().numpy().astype(np.float64),scores=result[2].cpu().numpy().astype(np.float64),
        estimated=invert_pose(result[3]).cpu().numpy().astype(np.float64))


def as_numpy(group,name=None):
    return {k:(v.numpy().astype(np.float64) if isinstance(v,torch.Tensor) else v) for k,v in group.items()} | (
        {'id':name} if name is not None else {})


def fuse(sample,mode,additional,cfg):
    current=as_numpy(sample['current'])
    if not sample['banks']:
        return fuse_correspondence_evidence(current,[],**cfg)
    fixed=as_numpy(sample['banks'][mode]['fixed_group'],'fixed-structure')
    dynamic={**additional,'id':'learned-structure'}
    # Current AND fixed nonlearning structure correspondences remain complete.
    # The common history mass is split by the existing solver across the two
    # independent auxiliary groups. Identical groups at step0 have exactly the
    # same total mass as the nonlearning reference; all arms share seed budget.
    return fuse_correspondence_evidence(current,[fixed,dynamic],**cfg)


def loss_terms(base,model,stored,mode):
    sample=stored['observations'];item=sample['banks'][mode]
    scores,_=scores_for(base,model,item['source'],sample['reference'],item['loss_pairs'])
    return fine_terms(scores,stored['labels'][mode].cuda())


@torch.no_grad()
def prepare(base,params,observed,query,cfg):
    views=bank_views(observed,cfg['bank'])
    sample={'id':observed['id'],'reference_name':observed['reference_name'],
            'current':{k:v.clone() for k,v in observed['baseline'].items()},'banks':{}}
    if views is None:return {'observations':sample,'labels':{}}
    banks,reference=views;sample['reference']=reference
    labels={}
    for mode,source in banks.items():
        pairs=frozen_pairs(base,source,reference,cfg['bank']['coarse_pairs'])
        offset=int(hashlib.sha256(query['id'].encode()).hexdigest()[:8],16)
        ids=np.sort(np.random.default_rng(cfg['seed']+offset).choice(len(pairs['source']),
                    min(cfg['bank']['loss_pairs'],len(pairs['source'])),replace=False))
        loss_pairs={k:v[ids] for k,v in pairs.items()}
        sample['banks'][mode]=dict(source=source,pairs=pairs,loss_pairs=loss_pairs)
        fixed=predict(base,None,sample,mode,learned=False)
        sample['banks'][mode]['fixed_group']={k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v for k,v in fixed.items()}
        patches=patch_inputs(source,reference,loss_pairs)
        labels[mode]=fine_labels(*[patches[k] for k in ('query_points','reference_points','query_masks','reference_masks')],
            torch.tensor(query['truth_for_evaluation_only'],dtype=torch.float32,device='cuda'),params.fine_loss.positive_radius).cpu()
    assert tensor_fingerprint(sample['current'])==tensor_fingerprint(observed['baseline'])
    return {'observations':sample,'labels':labels}
