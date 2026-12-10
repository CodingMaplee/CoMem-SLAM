"""Observed competing current correspondences and supervision of final OT ranks."""
import numpy as np
import torch
from torch.nn import functional as F

from comem.experiments.temporal_geometry_v1 import nodes, relation_context, device_nodes
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.training.aligned_proposals import observed_loss_pairs


def centered_competitors(delta, groups):
    """Zero group mean and |delta| <= original bound; singleton is unchanged."""
    if not len(delta):return delta
    count=torch.bincount(groups,minlength=int(groups.max())+1).to(delta.dtype)
    total=delta.new_zeros(len(count)).scatter_add(0,groups,delta)
    return (delta-total[groups]/count[groups])*.5


def choose_competitors(patches, probability, loss_ids, source_groups=128, candidates=4, seed=42):
    """No GT: top alternatives per physical source within the fixed patch set."""
    x=patches['query_points'].numpy();y=patches['reference_points'].numpy()
    sx,si=np.unique(x.reshape(-1,3),axis=0,return_inverse=True)
    ry,ri=np.unique(y.reshape(-1,3),axis=0,return_inverse=True)
    si=si.reshape(x.shape[:2]);ri=ri.reshape(y.shape[:2]);nr=len(ry)
    allkeys=si[:,:,None]*nr+ri[:,None,:]
    valid=(patches['query_masks'][:,:,None]&patches['reference_masks'][:,None,:]).numpy()
    active=np.zeros(len(x),dtype=bool);active[np.asarray(loss_ids)]=True
    flat=np.flatnonzero((valid&active[:,None,None]).reshape(-1))
    keys=allkeys.reshape(-1)[flat];scores=probability.numpy().reshape(-1)[flat]
    order=np.lexsort((flat,-scores,keys));unique=order[np.r_[True,np.diff(keys[order])!=0]]
    flat,keys,scores=flat[unique],keys[unique],scores[unique]
    order=np.lexsort((keys%nr,-scores,keys//nr));flat,keys,scores=flat[order],keys[order],scores[order]
    source_ids=keys//nr;starts=np.r_[0,np.flatnonzero(np.diff(source_ids))+1]
    ranks=np.arange(len(keys))-np.repeat(starts,np.diff(np.r_[starts,len(keys)]))
    source_choices=source_ids[starts]
    if len(source_choices):
        source_choices=source_choices[spatial_budget_indices(sx[source_choices],min(source_groups,len(source_choices)),seed=seed)]
    keep=(ranks<candidates)&np.isin(source_ids,source_choices)
    flat,keys,scores=flat[keep],keys[keep],scores[keep]
    selected_sources,groups=np.unique(keys//nr,return_inverse=True)
    nd=nodes(sx[keys//nr],ry[keys%nr],scores,0)
    sorter=np.argsort(keys);positions=np.searchsorted(keys[sorter],allkeys.reshape(-1))
    hit=positions<len(keys);cells=np.flatnonzero(hit&valid.reshape(-1))
    cells=cells[keys[sorter[positions[cells]]]==allkeys.reshape(-1)[cells]]
    assignment=sorter[positions[cells]]
    bsz,qsz,rsz=allkeys.shape;block=qsz*rsz
    mapping=np.full(bsz,-1,dtype=np.int64);mapping[np.asarray(loss_ids)]=np.arange(len(loss_ids))
    sub=mapping[cells//block]>=0;subcells=mapping[cells[sub]//block]*block+cells[sub]%block
    # First candidate of each source is the maximum original OT probability.
    first=np.r_[0,np.flatnonzero(np.diff(groups))+1];representatives=flat[first]
    result=dict(nodes=nd,groups=torch.from_numpy(groups),source_ids=torch.from_numpy(selected_sources),
        update_cells=torch.from_numpy(cells),update_nodes=torch.from_numpy(assignment),
        loss_update_cells=torch.from_numpy(subcells),loss_update_nodes=torch.from_numpy(assignment[sub]),
        representative_batch=torch.from_numpy(mapping[representatives//block]),
        representative_query=torch.from_numpy((representatives%block)//rsz))
    assert set(result['loss_update_nodes'].tolist())==set(range(len(keys)))
    return result


@torch.no_grad()
def capture_current(runner, row, cfg):
    capture={}
    def ot(_m,args):capture['ot']=[v.detach().cpu().clone() for v in args]
    def fine(_m,args):capture['fine']=[v.detach().cpu().clone() for v in args]
    a=runner.base.optimal_transport.register_forward_pre_hook(ot)
    b=runner.base.fine_matching.register_forward_pre_hook(fine)
    try:out=runner.predict(row['id'],row['reference'])
    finally:a.remove();b.remove()
    raw,qmask,rmask=capture['ot'];xp,yp,qm,rm,log,coarse=capture['fine']
    assert torch.equal(qmask,qm) and torch.equal(rmask,rm)
    assert torch.equal(out['estimated_transform'].cpu(),torch.tensor(row['baseline']['estimated']))
    patches=dict(query_points=xp,reference_points=yp,query_masks=qm,reference_masks=rm)
    pairs=dict(source=out['anc_node_corr_indices'].cpu(),reference=out['pos_node_corr_indices'].cpu(),scores=coarse)
    chosen=observed_loss_pairs(pairs,row['id'],0,cfg['patches'])
    lookup=list(zip(pairs['source'].tolist(),pairs['reference'].tolist()))
    ids=torch.tensor([lookup.index(p) for p in zip(chosen['source'].tolist(),chosen['reference'].tolist())])
    competition=choose_competitors(patches,log.exp(),ids,cfg['source_groups'],cfg['candidates_per_source'],cfg['seed'])
    current={k:out[v].cpu().clone() for k,v in dict(source='anc_corr_points',reference='pos_corr_points',scores='corr_scores',estimated='estimated_transform').items()}
    return dict(raw_logits=raw,patches=patches,coarse_scores=coarse,loss_ids=ids,
        initial_loss_log_scores=out['matching_scores'][ids].cpu(),competition=competition,original=current,
        relative=torch.eye(4),id='original-current')


def update_logits(packed, delta, subset=False):
    cp=packed['competition'];raw=packed['raw_logits']
    if subset:raw=raw[packed['loss_ids']]
    raw=raw.cuda();prefix='loss_' if subset else ''
    return raw.reshape(-1).index_add(0,cp[prefix+'update_cells'].cuda(),delta[cp[prefix+'update_nodes'].cuda()]).reshape_as(raw)


def alias_scores(log_scores, packed):
    cp=packed['competition'];values=log_scores[:,:-1,:-1].reshape(-1)[cp['loss_update_cells'].cuda()]
    result=values.new_full((len(cp['nodes']['source']),),-torch.inf)
    return result.scatter_reduce(0,cp['loss_update_nodes'].cuda(),values,reduce='amax',include_self=True)


@torch.no_grad()
def labels_after_selection(packed, truth, cfg):
    cp=packed['competition'];t=torch.as_tensor(truth,dtype=torch.float32)
    x,y=cp['nodes']['source'],cp['nodes']['reference']
    residual=(x@t[:3,:3].T+t[:3,3]-y).norm(dim=-1)
    p=packed['patches'];ids=packed['loss_ids'];b=cp['representative_batch'];q=cp['representative_query']
    selected_x=p['query_points'][ids][b,q]
    refs=p['reference_points'][ids][b];valid=p['reference_masks'][ids][b]
    dist=(selected_x[:,None]@t[:3,:3].T+t[:3,3]-refs).norm(dim=-1).masked_fill(~valid,torch.inf)
    reject=(dist.min(-1).values>cfg['bad_quality_radius_m'])
    first=torch.cat((torch.tensor([True]),cp['groups'][1:]!=cp['groups'][:-1]))
    preserve=residual[first]<cfg['high_quality_radius_m']
    return dict(residual=residual,reject=reject,preserve=preserve)


def final_competition_loss(log_scores, packed, labels, cfg):
    cp=packed['competition'];score=alias_scores(log_scores,packed);groups=cp['groups'].cuda()
    residual=labels['residual'].cuda();rank=[];repair=[]
    for group in range(len(cp['source_ids'])):
        pos=(groups==group)&(residual<cfg['high_quality_radius_m'])
        bad=(groups==group)&(residual>cfg['bad_quality_radius_m'])
        if pos.any() and bad.any():
            rank.append(torch.logsumexp(score[pos|bad],0)-torch.logsumexp(score[pos],0))
            repair.append(not bool((residual[groups==group][0]<cfg['high_quality_radius_m']).item()))
    zero=log_scores.sum()*0
    ranking=torch.stack(rank).mean() if rank else zero
    b=cp['representative_batch'].cuda();q=cp['representative_query'].cuda()
    row=log_scores[b,q];reject=labels['reject'].cuda();preserve=labels['preserve'].cuda()
    unmatched=(-F.log_softmax(row,-1)[reject,-1]).mean() if reject.any() else zero
    if preserve.any():
        teacher=F.softmax(packed['initial_loss_log_scores'].cuda()[b,q],-1).detach()
        preservation=F.kl_div(F.log_softmax(row[preserve],-1),teacher[preserve],reduction='batchmean')
    else:preservation=zero
    return dict(loss=ranking+cfg['unmatched_weight']*unmatched+cfg['preservation_weight']*preservation,
        rank=ranking,unmatched=unmatched,preservation=preservation,informative=len(rank),repairable=sum(repair))


def loss_for(base,model,observed,labels,mode,cfg):
    packed=observed['current'];cp=packed['competition']
    context,_=relation_context(observed['nodes'],0,mode,cfg['context_nodes'],cfg['cross_own_context_nodes'],cfg['seed'])
    output=model(device_nodes(cp['nodes']),device_nodes(context))
    delta=centered_competitors(output['delta'],cp['groups'].cuda())
    log=base.optimal_transport(update_logits(packed,delta,True),
        packed['patches']['query_masks'][packed['loss_ids']].cuda(),packed['patches']['reference_masks'][packed['loss_ids']].cuda())
    return {**final_competition_loss(log,packed,labels,cfg), 'mean_abs_delta':delta.abs().mean()}
