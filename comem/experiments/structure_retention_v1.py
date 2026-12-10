"""Candidate pools before capacity pruning; retain physical node coordinates."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from comem.experiments.structural_memory_v1 import subset,partition
from comem.runtime.structural_memory_v1 import structure_from_history
from comem.runtime.geometry_budget import spatial_budget_indices,_mix64


def priority(points):
    bits=np.ascontiguousarray(np.asarray(points,dtype=np.float64)).view(np.uint64).reshape(-1,3)
    return _mix64(bits[:,0]^_mix64(bits[:,1])^_mix64(_mix64(bits[:,2]))^np.uint64(42))


def ranked(points,scores):
    return np.lexsort((np.arange(len(points)),priority(points),-np.asarray(scores,dtype=float)))


def candidates(observed,current,cfg,representation,truth=None):
    core=subset(current,64,512)
    ref=partition(subset(observed['reference'],128,2048),cfg['patch_points'])
    pools={}
    for level,cell in [('coarse',cfg['coarse_cell_m']),('fine',cfg['fine_cell_m'])]:
        if representation=='memory':
            capacity=sum(len(h['memory']['source'][level+'_points']) for h in observed['histories'])
            slots=structure_from_history(observed['histories'],level,capacity,cell)
            x=torch.from_numpy(slots.points);mask=torch.from_numpy(slots.mask)
            f=(torch.from_numpy(slots.members)*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
            meta=(torch.from_numpy(slots.metadata)*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        elif representation=='current':
            # Extra current nodes are real input points, not fabricated past copies.
            x=current[level+'_points'];f=current[level+'_features']
            d=cKDTree(core[level+'_points'].numpy()).query(x.numpy())[0]
            keep=np.flatnonzero(d>1e-5);x,f=x[keep],f[keep]
            meta=torch.zeros((len(x),5));meta[:,2]=1.;meta[:,3]=np.log(2.);meta[:,4]=1.
        else:raise ValueError('Unknown representation')
        if len(x):
            distances,indices=cKDTree(core[level+'_points'].numpy()).query(x.numpy())
            nearest=core[level+'_features'][indices]
        else:distances=np.zeros(0);nearest=f.clone()
        novelty=1-np.exp(-(distances/1.6)**2/2)
        extras=torch.tensor(np.stack([np.tanh(distances/4),novelty,np.full(len(x),level=='fine')],-1),dtype=torch.float32)
        ids=spatial_budget_indices(ref[level+'_points'].numpy(),min(512 if level=='fine' else 128,len(ref[level+'_points'])),seed=42)
        pools[level]={'points':x,'features':f,'near_current_features':nearest,'metadata':torch.cat([meta[:,:4],extras,torch.full((len(x),1),float(representation=='memory'))],-1),
                      'reference_features':ref[level+'_features'][ids]}
    if len(pools['coarse']['points']):
        fine_parent=cKDTree(pools['coarse']['points'].numpy()).query(pools['fine']['points'].numpy())[1]
    else:fine_parent=np.zeros(len(pools['fine']['points']),dtype=np.int64)
    # Offline labels never enter the selection/forward function.
    labels=None
    if truth is not None:
        t=np.asarray(truth);x=pools['fine']['points'].numpy();aligned=x@t[:3,:3].T+t[:3,3]
        support=cKDTree(ref['fine_points'].numpy()).query(aligned)[0]<1.6
        good=np.bincount(fine_parent,weights=support,minlength=len(pools['coarse']['points'])) if len(pools['coarse']['points']) else np.zeros(0)
        labels={'fine':torch.from_numpy(support),'coarse':torch.tensor(good>=3,dtype=torch.bool)}
    return {'core':core,'reference':ref,'pools':pools,'labels':labels}


def select(pool,scores,count):
    return np.sort(ranked(pool['points'].numpy(),scores)[:min(count,len(pool['points']))])


def allocate_fine(pool,selected_coarse,scores,budget=512):
    points=pool['points'].numpy();order=ranked(points,scores)
    if not len(selected_coarse) or budget>=len(points):return np.sort(order[:min(budget,len(points))])
    group=cKDTree(selected_coarse).query(points)[1];quota=max(1,budget//len(selected_coarse))
    selected=[];counts=np.zeros(len(selected_coarse),dtype=int)
    for ix in order:
        if counts[group[ix]]<quota:
            selected.append(int(ix));counts[group[ix]]+=1
        if len(selected)==budget:break
    seen=set(selected)
    for ix in order:
        if len(selected)==budget:break
        if int(ix) not in seen:selected.append(int(ix));seen.add(int(ix))
    return np.sort(np.asarray(selected,dtype=int))


def matcher_inputs(pool,coarse_scores,fine_scores,cfg):
    c,f=pool['pools']['coarse'],pool['pools']['fine'];core=pool['core']
    ci=select(c,coarse_scores,64)
    fi=allocate_fine(f,c['points'][ci].numpy(),fine_scores,512)
    source={'current_nodes':len(core['coarse_points']),'current_fine':len(core['fine_points']),'coarse_slots':None,'fine_slots':None}
    for level,ids in [('coarse',ci),('fine',fi)]:
        for kind in ('points','features'):source[level+'_'+kind]=torch.cat([core[level+'_'+kind],pool['pools'][level][kind][ids]])
    # The fixed matcher can read a singleton context, but its geometry is never moved.
    if len(ci):
        for level,ids in [('coarse',ci),('fine',fi)]:
            feat=pool['pools'][level]['features'][ids]
            source[level+'_slots']={'members':feat[:,None],'mask':torch.ones((len(ids),1),dtype=torch.bool),
                                   'metadata':torch.zeros((len(ids),1,5))}
    source=partition(source,cfg['patch_points'])
    return source,pool['reference'],{'selected_coarse':ci.tolist(),'selected_fine':fi.tolist(),
        'candidate_coarse':len(c['points']),'candidate_fine':len(f['points']),
        'source_coarse':len(source['coarse_points']),'source_fine':len(source['fine_points'])}
