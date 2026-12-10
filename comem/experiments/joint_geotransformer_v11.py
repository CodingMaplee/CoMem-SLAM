"""Live full-GT training and observation-only inference for V11.

Frozen encoder views may be cached; learned GT features/logits are recomputed.
Labels are created only after observation-only coarse/fine proposals exist.
"""
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from comem.experiments import frame_evidence_v5 as f
from comem.experiments.geotransformer_memory import model_inputs, coarse_pairs, patch_batch
from comem.experiments.temporal_geometry_v1 import nodes, correspondence_group
from comem.experiments.final_registration_v10 import solve
from comem.evaluation.temporal_correspondence_geometry import correspondence_indices
from comem.runtime.joint_correspondence_evidence import _unique
from comem.training.geometry_supervision import patch_geometry_loss


def mode_for(arm):
    if arm not in ('joint-memory','joint-current','adapter-memory'):
        raise ValueError(arm)
    return 'current-only' if arm == 'joint-current' else 'memory'


def node_group(group, slot):
    ids = correspondence_indices(*[group[k] for k in ('source','reference','scores')],512)
    return nodes(*[group[k][ids] for k in ('source','reference','scores')],slot)


@torch.no_grad()
def native_history_context(base,pack,initial,target):
    """Exact V1 context sampling: native frame first, float32 alignment second."""
    p=pack['patches'];prob=initial.cuda()[:,:-1,:-1].exp()
    mask=base.fine_matching.compute_correspondence_matrix(prob,p['query_masks'].cuda(),p['reference_masks'].cuda())
    b,q,r=torch.nonzero(mask,as_tuple=True)
    x=p['query_points'][b.cpu(),q.cpu()];y=p['reference_points'][b.cpu(),r.cpu()];w=prob[b,q,r].cpu()
    ids=correspondence_indices(x.numpy(),y.numpy(),w.numpy(),512)
    rel=pack['relative'];aligned=x[ids]@rel[:3,:3].T+rel[:3,3]
    return nodes(aligned,y[ids],w[ids],target)


def raw_for(output, patches):
    q = torch.cat((output['source_fine'],torch.zeros_like(output['source_fine'][:1])))
    r = torch.cat((output['reference_fine'],torch.zeros_like(output['reference_fine'][:1])))
    return torch.einsum('bnd,bmd->bnm',q[patches['query_indices']],r[patches['reference_indices']])/q.shape[-1]**.5


def live_pack(base, model, observed, slot, mode, count=64):
    history = observed['histories'][slot]
    output = model(**model_inputs(observed,history,mode))
    pairs = coarse_pairs(base,output,history[mode]['source'],observed['reference'],count)
    patches = patch_batch(history[mode]['source'],observed['reference'],pairs)
    raw = raw_for(output,patches)
    pack = dict(id='history-'+str(slot),relative=history[mode]['estimated_source_to_current'],
        raw_logits=raw,patches={k:v.cpu() for k,v in patches.items()},coarse_scores=pairs['scores'])
    return pack,output,pairs


def scores(base,pack,raw,*,checkpoint_ot=False):
    qm,rm = [pack['patches'][k].cuda() for k in ('query_masks','reference_masks')]
    if checkpoint_ot and torch.is_grad_enabled() and raw.requires_grad:
        return checkpoint(base.optimal_transport,raw,qm,rm,use_reentrant=False)
    return base.optimal_transport(raw,qm,rm)


def revised_scores(base,pack,cp,delta,cfg):
    raw=pack['raw_logits'].cuda()
    raw=raw.reshape(-1).index_add(0,cp['update_cells'].long().cuda(),delta[cp['update_nodes'].long().cuda()]).reshape_as(raw)
    return scores(base,pack,raw,checkpoint_ot=cfg['ot_activation_checkpoint'])


def absolute_support(base,pack,log,fixed_groups,target,truth,radius=1.6):
    """Actual new accepted target defines its eligibility, never old target pairs."""
    x,y,w=f.evidence_weights(base,pack,log); zero=log.sum()*0
    target_pairs=len(w)
    groups={i:_unique(g) for i,g in enumerate(fixed_groups) if i!=target}
    usable=[i for i,e in groups.items() if i>0 and e is not None and len(e[0])>=3]
    if target>0 and target_pairs>=3:usable.append(target)
    if target_pairs<3:
        return zero,dict(eligible=False,accepted=target_pairs,gt_support=0.,dynamic_target=True)
    fixed=0.;support=0
    for i,e in groups.items():
        if e is None or (i>0 and i not in usable):continue
        xx,yy,ww=e;distance=f.residuals(xx,yy,truth);support+=int((distance<radius).sum())
        fixed+=float(np.maximum(1-(distance/radius)**2,0)**2@ww)*(1 if i==0 else 1/len(usable))
    distance=f.residuals(x,y,truth);support+=int((distance<radius).sum())
    if support<3:
        return zero,dict(eligible=False,accepted=target_pairs,gt_support=0.,dynamic_target=True)
    kernel=torch.tensor(np.maximum(1-(distance/radius)**2,0)**2,device=log.device,dtype=w.dtype)
    value=(kernel*w).sum()*(1 if target==0 else 1/len(usable))+fixed
    mass=1.+bool(usable)
    return -torch.log(value/mass+1e-6),dict(eligible=True,accepted=target_pairs,
        gt_support=float(value.detach()),dynamic_target=True,target_gt_pairs=int((distance<radius).sum()))


def loss(base,model,head,teacher,value,row,target,mode,cfg):
    observed=value['observed'];reference=value['references'][mode]
    if target:
        # Teacher is detached and runs before the live graph to limit memory.
        with torch.no_grad():
            teacher_output=teacher(**model_inputs(observed,observed['histories'][target-1],mode))
        pack,output,_=live_pack(base,model,observed,target-1,mode,cfg['budget']['coarse_pairs'])
        with torch.no_grad():
            teacher_patches={k:v.cuda() for k,v in pack['patches'].items()}
            teacher_log=scores(base,pack,raw_for(teacher_output,teacher_patches)).detach().cpu()
        target_geometry=value['coarse_labels'][mode][target-1]
        coarse=pack['raw_logits'].sum()*0
        if target_geometry['positive'].any():
            label={k:v.cuda() for k,v in target_geometry.items()}
            coarse=patch_geometry_loss(dict(anc_feats_coarse=output['source_coarse'],pos_feats_coarse=output['reference_coarse']),label)['loss']
    else:
        pack=value['current'];output=None
        with torch.no_grad():teacher_log=scores(base,pack,pack['raw_logits'].cuda()).cpu()
        coarse=next(head.parameters()).sum()*0
    with torch.no_grad():
        initial=scores(base,pack,pack['raw_logits'].detach().cuda()).cpu()
        cp=f.proposals(pack,initial,target,cfg['source_groups'],cfg['candidates_per_source'],cfg['seed'])
        group=correspondence_group(base,pack,initial.cuda())
        nd=native_history_context(base,pack,initial,target) if target else node_group(group,target)
        context=f.context_for(dict(nodes=[nd]),0,'within',cfg)
        labels=f.calibration_labels(pack,cp,teacher_log,row['truth_for_evaluation_only'])
    delta=f.corrections(head,cp,context,cfg['chunk_groups'])
    log=revised_scores(base,pack,cp,delta,cfg)
    cal,preserve=f.calibration_loss(log,cp,labels)
    absolute,info=absolute_support(base,pack,log,reference['groups'],target,row['truth_for_evaluation_only'])
    total=cal+cfg['absolute_weight']*absolute+cfg['teacher_weight']*preserve+cfg['coarse_weight']*coarse
    return dict(loss=total,calibration=cal,absolute=absolute,preservation=preserve,coarse=coarse,
        gt_support=info['gt_support'],eligible=int(info['eligible']),target=target,
        accepted=info['accepted'],raw_requires_grad=pack['raw_logits'].requires_grad)


@torch.no_grad()
def infer(base,model,head,value,mode,cfg):
    reference=value['references'][mode]
    if not value['observed']['histories']:
        return solve(reference,reference['groups'],cfg['solver'])
    packs=[value['current']];groups=[reference['groups'][0]]
    for slot in range(len(value['observed']['histories'])):
        pack,_,_=live_pack(base,model,value['observed'],slot,mode,cfg['budget']['coarse_pairs'])
        groups.append(correspondence_group(base,pack,scores(base,pack,pack['raw_logits'])))
        packs.append(pack)
    updated=[]
    for target,pack in enumerate(packs):
        initial=scores(base,pack,pack['raw_logits'].cuda()).cpu()
        cp=f.proposals(pack,initial,target,cfg['source_groups'],cfg['candidates_per_source'],cfg['seed'])
        nd=native_history_context(base,pack,initial,target) if target else node_group(groups[target],target)
        context=f.context_for(dict(nodes=[nd]),0,'within',cfg)
        delta=f.corrections(head,cp,context,cfg['chunk_groups'])
        log=revised_scores(base,pack,cp,delta,cfg)
        updated.append(correspondence_group(base,pack,log))
    return solve(reference,updated,cfg['solver'])
