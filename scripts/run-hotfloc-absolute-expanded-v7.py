#!/usr/bin/env python3
"""Real training expansion, hard independent validation, absolute GT evidence."""
import argparse
from collections import OrderedDict, Counter
import hashlib
import importlib.util
from pathlib import Path
import time

import numpy as np
import torch

from comem.evaluation.candidates import save_json
from comem.evaluation.temporal_alignment import pose_errors
from comem.experiments.samford import REPO, read, save_tensor, SamfordRunner
from comem.experiments import frame_evidence_v5 as f
from comem.experiments.absolute_support_v7 import frame_loss
from comem.experiments.geotransformer_memory import cloud_view, predict_history
from comem.experiments.temporal_geometry_v1 import nodes, pack_history, correspondence_group
from comem.evaluation.temporal_correspondence_geometry import correspondence_indices
from comem.models.memory_geotransformer_v1 import MemoryGeoTransformerV1
from comem.models.current_competition_precenter_v3 import graph
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.training.coarse import sha256_file, parameter_digest

CONFIG=REPO/'config/hotfloc/absolute-expanded-v7.json'
SOURCES=['scripts/run-hotfloc-absolute-expanded-v7.py','comem/experiments/absolute_support_v7.py',
         'tests/test_absolute_support_v7.py','config/hotfloc/absolute-expanded-v7.json']


def cache_path(root, dataset, name):
    return str(Path(root)/(hashlib.sha256((str(dataset)+'/'+name).encode()).hexdigest()+'.pt'))


def select():
    c=read(CONFIG); root=Path(c['output']); root.mkdir(exist_ok=True)
    if (root/'selection.json').exists():
        value=read(root/'selection.json'); assert value['config']==c
        return value
    old=read(Path(c['parent_trial'])/'data.json')['rows']; index=read(c['natural_train_index']); added=[]; protected={}
    old_zero={r['id']:r['v1'] for r in read(Path(c['parent_trial'])/'frame-cross/step-000.json')['rows']}
    output={'train':old['train'].copy(),'validation':[]}
    for r in old['validation']:
        rr={**r,'row':{**r['row'],'formal_v1':old_zero[r['row']['id']],'validation_group':'samford-regression'}}
        output['validation'].append(rr)
    manifests={}; registrations={}
    for r in index['splits']['train']:
        assert not r['synthetic_partial_view']
        kind=r['condition']; src=index['sources'][kind]
        if kind not in manifests:
            manifests[kind]=read(src['manifest']); registrations[kind]=read(src['registration_report'])
            for p in [src['manifest'],src['registration_report'],src['ranking_report']]: protected[p]=sha256_file(p)
        m=manifests[kind]; pos=int(np.argmax(r['msgv_scores']))
        pair=next(p for p in registrations[kind]['pairs'] if p['query_file']==r['query'] and p['candidate_position']==pos)
        ref=pair['reference_file']; truth=np.linalg.inv(np.asarray(m['observations'][ref]['pose']))@np.asarray(m['observations'][r['query']]['pose'])
        paths={r['query']:r['query_cache'],**dict(zip(r['history'],r['history_cache'])),ref:r['reference_cache'][pos]}
        row=dict(id=r['query'],reference=ref,history=r['history'],split='train',scene=kind,
            truth_for_evaluation_only=truth.tolist(),baseline={k:pair[k] for k in ('estimated','rte','rre','success')})
        added.append(dict(row=row,new_kind='natural-train',clouds={n:dict(cache=p,source=str(Path(m['processed_root'])/n)) for n,p in paths.items()}))
    regional=Path(c['regional_dev_root']); m=read('/datasets/hotfloc/selector-hard-dev-v2/manifest.json')
    protected[str(regional/'data/metadata.json')]=sha256_file(regional/'data/metadata.json')
    protected['/datasets/hotfloc/selector-hard-dev-v2/manifest.json']=sha256_file('/datasets/hotfloc/selector-hard-dev-v2/manifest.json')
    for w in read(regional/'data/metadata.json')['queries']:
        if w['run'] not in c['regional_train_records']: continue
        stem=w['run']+'--'+Path(w['query']).stem
        e=torch.load(regional/'evidence'/(stem+'.pt'),map_location='cpu',weights_only=True)
        native=read(regional/'native'/(stem+'.json')); pos=int(e['beta'].argmax()); pair=native['pairs'][pos];ref=e['references'][pos]
        assert pair['reference']==ref
        truth=np.linalg.inv(np.asarray(m['observations'][ref]['pose']))@np.asarray(m['observations'][w['query']]['pose'])
        names=[w['query'],*w['history'],ref]
        row=dict(id=w['query'],reference=ref,history=w['history'],split='train',scene='regional-'+w['run'],
            truth_for_evaluation_only=truth.tolist(),baseline={k:pair[k] for k in ('estimated','rte','rre','success')})
        added.append(dict(row=row,new_kind='former-regional-development',
            clouds={n:dict(cache=cache_path(regional/'clouds',m['processed_root'],n),source=str(Path(m['processed_root'])/n)) for n in names}))
    assert len(added)==110 and len({r['row']['id'] for r in added})==110
    output['train']+=added
    qindex=read(c['qcat_index']); dataset=qindex['dataset_root']
    for row in read(c['qcat_data'])['rows']['validation']:
        archive=Path(c['qcat_archive'])/(Path(row['id']).stem+'.json'); a=read(archive)
        names=[row['id'],*row['history'],row['reference']]
        rr={**row,'formal_v1':a['predictions']['memory'],'validation_group':'qcat-natural'}
        output['validation'].append(dict(row=rr,new_kind='qcat-validation',archive_file=str(archive),
            source_observation=str(Path('/output/hotfloc/geotransformer-memory-v1/qcat/samples/validation')/(Path(row['id']).stem+'.pt')),
            source_observation_sha256=row['sample_sha256'],
            clouds={n:dict(cache=cache_path(c['qcat_cache'],dataset,n),source=str(Path(dataset)/n)) for n in names}))
    train={n for r in output['train'] for n in [r['row']['id'],*r['row']['history']]}
    val={n for r in output['validation'] for n in [r['row']['id'],*r['row']['history']]}
    assert not train&val
    assert not any(n.startswith('QCAT/') or '_V-02_' in n or '_V-04_' in n or '_K-04_' in n for n in train)
    extra=Counter(r['row']['scene'] for r in added)
    for p in [CONFIG,Path(c['natural_train_index']),Path(c['qcat_data']),Path(c['qcat_index']),Path('/output/hotfloc/independent-record-reservation-v1/reservation.json')]:protected[str(p)]=sha256_file(p)
    summary=dict(train_queries=len(output['train']),additional_train=len(added),additional_by_source=dict(extra),
        train_original_success=sum(r['row']['baseline']['success'] for r in output['train']),
        validation_queries=len(output['validation']),samford_queries=208,qcat_queries=753,
        qcat_original_success=sum(r['row']['baseline']['success'] for r in output['validation'] if r['row']['id'].startswith('QCAT/')),
        qcat_v1_success=sum(r['row']['formal_v1']['success'] for r in output['validation'] if r['row']['id'].startswith('QCAT/')),
        train_validation_query_history_overlap=0,old_regional50_no_longer_independent_validation_in_this_trial=True,
        qcat_never_training=True,blind_final_test_claimed=False,new_downloads=False)
    value=dict(config=c,rows=output,summary=summary,protected=protected,
        selection='All60 old natural-training rows and all50 K01/K02 regional development rows, without outcome filtering; old Samford train/val unchanged; fullQCAT val.',
        former_dev_reuse_disclosed=True)
    save_json(root/'selection.json',value);print(summary,flush=True);return value


def setup():
    spec=importlib.util.spec_from_file_location('v5_frozen',REPO/'scripts/run-hotfloc-frame-evidence-v5.py')
    d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d); parent=d.setup(); extra=read(CONFIG)
    cfg={**read(Path(extra['parent_trial'])/'plan.json')['config'],**extra};root=Path(cfg['output']);root.mkdir(exist_ok=True)
    old=read(Path(extra['parent_trial'])/'inputs.json');protected=dict(old['protected_sha256'])
    for p in [Path(extra['parent_trial'])/n for n in ('inputs.json','plan.json','data.json','training.json','preflight.json')]:protected[str(p)]=sha256_file(p)
    if (root/'selection.json').exists(): protected.update(read(root/'selection.json')['protected'])
    value=dict(config=cfg,source_sha256={**old['source_sha256'],**{n:sha256_file(REPO/n) for n in SOURCES}},protected_sha256=protected,
        parent_checks=d.check(parent),selection_sha256=sha256_file(root/'selection.json'),no_git_commit_or_push=True)
    if (root/'inputs.json').exists():assert read(root/'inputs.json')==value,'Frozen V7 implementation changed'
    else:save_json(root/'inputs.json',value)
    state=(cfg,root,*parent[2:]);original_store=d.Store
    class Store(original_store):
        def get(self,r):
            if 'sample_file' not in r:return super().get(r)
            return self.tensor(r['sample_file'],r['sample_sha256'])
    d.Store=Store;d.validate=lambda state,model,arm,step:validate(d,state,model,arm,step)
    d.loss=lambda state,model,value,row,target,mode,objective:loss(state,model,value,row,target,mode)
    return d,state


class CloudRouter:
    observation=SamfordRunner.observation
    predict=SamfordRunner.predict
    def __init__(self,original):
        self.base=original.base;self.params=original.params;self.provenance=original.provenance;self.loaded=OrderedDict();self.verified=set();self.paths={}
    def cloud(self,n):
        if n not in self.loaded:
            p=self.paths[n];v=torch.load(p['cache'],map_location='cpu',weights_only=True)
            assert v['file']==n and v['provenance']==self.provenance,n
            if n not in self.verified:assert sha256_file(p['source'])==v['source_sha256'];self.verified.add(n)
            self.loaded[n]=v
            if len(self.loaded)>24:self.loaded.popitem(last=False)
        else:self.loaded.move_to_end(n)
        return self.loaded[n]


@torch.no_grad()
def capture(runner,row):
    saved={}
    a=runner.base.optimal_transport.register_forward_pre_hook(lambda m,args:saved.update(ot=[x.detach().cpu().clone() for x in args]))
    b=runner.base.fine_matching.register_forward_pre_hook(lambda m,args:saved.update(fine=[x.detach().cpu().clone() for x in args]))
    try:out=runner.predict(row['id'],row['reference'])
    finally:a.remove();b.remove()
    raw,qm,rm=saved['ot'];x,y,qmask,rmask,log,coarse=saved['fine']
    original={k:out[v].cpu().clone() for k,v in dict(source='anc_corr_points',reference='pos_corr_points',scores='corr_scores',estimated='estimated_transform').items()}
    pack=dict(raw_logits=raw,patches=dict(query_points=x,reference_points=y,query_masks=qmask,reference_masks=rmask),
        coarse_scores=coarse,original=original,relative=torch.eye(4),id='original-current')
    return pack,out


@torch.no_grad()
def source_observation(runner,row,current,out,budget,root):
    # Build only observed features/views; no GT labels are needed here.
    cur=runner.cloud(row['id']);ref=runner.cloud(row['reference']);ids=spatial_budget_indices(out['anc_points_coarse'].cpu().numpy(),min(128,len(out['anc_points_coarse'])),seed=42)
    obs=dict(id=row['id'],reference_name=row['reference'],baseline=current,
        reference=cloud_view(runner,ref,min(128,len(ref['features'])),min(2048,len(ref['points'][runner.base.depth_fine]))),
        context=dict(features=out['anc_feats_coarse'].cpu()[ids],points=out['anc_points_coarse'].cpu()[ids]),histories=[])
    for slot,name in enumerate(row['history']):
        path=root/'relative'/(hashlib.sha256((name+'--'+row['id']).encode()).hexdigest()+'.json')
        if path.exists():estimate=read(path)['estimated']
        else:
            estimate=runner.predict(name,row['id'])['estimated_transform'].cpu().tolist()
            save_json(path,dict(history=name,current=row['id'],estimated=estimate,no_gt_input=True))
        h=runner.cloud(name);nc=min(128,len(h['features']),len(cur['features']));nf=min(2048,len(h['points'][runner.base.depth_fine]),len(cur['points'][runner.base.depth_fine]))
        obs['histories'].append(dict(name=name,slot=slot,age_seconds=float(Path(row['id']).stem)-float(Path(name).stem),
            memory=dict(source=cloud_view(runner,h,nc,nf),estimated_source_to_current=torch.tensor(estimate,dtype=torch.float32))))
    return obs


@torch.no_grad()
def build(d,state,record,router,untrained):
    cfg,root,_,previous=state;prior=previous[3];base=prior[6].base;v1=prior[7];row=record['row'];router.paths.update(record['clouds'])
    current,out=capture(router,row);pred=current['original']['estimated'].numpy();replay=np.max(np.abs(pred-np.asarray(row['baseline']['estimated'])))
    assert replay<1e-5,(row['id'],'original baseline replay changed',replay)
    if record['new_kind']=='qcat-validation':
        assert sha256_file(record['source_observation'])==record['source_observation_sha256']
        observed=torch.load(record['source_observation'],map_location='cpu',weights_only=True)['observations'];archive=read(record['archive_file'])
        retained=[(r['id'],np.asarray(r['estimated'])) for r in archive['retained']]
    else:
        observed=source_observation(router,row,current['original'],out,prior[5]['budget'],root)
        retained=[]
        for h in observed['histories']:
            g=predict_history(base,untrained,observed,h,'memory',64)
            retained.append(('retained-untrained-history-'+str(h['slot']),g['estimated']))
    ids=correspondence_indices(*[current['original'][k].numpy() for k in ('source','reference','scores')],512)
    nd=[nodes(*[current['original'][k][ids] for k in ('source','reference','scores')],0)]
    packs=[current];groups=[d.array_group(current['original'])]
    relation_cfg=read(REPO/'config/hotfloc/temporal-correspondence-geometry-v1.json')
    for h in observed['histories']:
        p,g=pack_history(base,v1,observed,h,relation_cfg,64);packs.append(p);groups.append(g);nd.append(p['nodes'])
    obs=dict(nodes=nd,packs=packs,groups=groups,retained=retained,v1_pose=None)
    zero=d.solve(obs,groups,prior[5]['solver'],keep_v1=False)
    if record['new_kind']=='qcat-validation':assert np.array_equal(zero['estimated'],np.asarray(row['formal_v1']['estimated'])),(row['id'],'V1 QCAT replay')
    obs['v1_pose']=zero['estimated'].tolist();cps=[];logs=[];cover=[]
    for target,p in enumerate(packs):
        log=base.optimal_transport(p['raw_logits'].cuda(),p['patches']['query_masks'].cuda(),p['patches']['reference_masks'].cuda())
        cp=f.proposals(p,log,target,cfg['source_groups'],cfg['candidates_per_source'],cfg['seed'])
        cps.append(cp);logs.append(log.cpu());cover.append(d.coverage(base,p,cp,log))
    # Only now read geometric labels, after observation/relative/pose/proposal selection.
    labels=[f.calibration_labels(p,cp,log,row['truth_for_evaluation_only'],cfg['calibration_sigma'],cfg['calibration_radius']) for p,cp,log in zip(packs,cps,logs)]
    baseline=dict(estimated=pred.tolist(),**pose_errors(pred,row['truth_for_evaluation_only']))
    formal=dict(estimated=zero['estimated'].tolist(),**pose_errors(zero['estimated'],row['truth_for_evaluation_only']))
    rr={**row,'baseline':baseline,'formal_v1':formal}
    return dict(observations=obs,proposals=cps,labels=labels,pose_pool=[v['estimated'] for v in zero['candidates']],
        zero_prediction=dict(estimated=zero['estimated'].tolist(),selected=zero['selected'],hypotheses=zero['candidates'],current_estimated=pred.tolist()),
        coverage=cover,row=rr,original_replay_max_abs=float(replay))


@torch.no_grad()
def prepare(d,state):
    cfg,root,_,previous=state;selection=read(root/'selection.json');router=CloudRouter(previous[3][6]);output={}
    untrained=MemoryGeoTransformerV1(router.base.coarse_feat_refiner[0],**read(REPO/'config/hotfloc/geotransformer-memory-v1.json')['model']).cuda().eval()
    before=parameter_digest(router.base);v1=parameter_digest(previous[3][7])
    for split,records in selection['rows'].items():
        result=[]
        for i,r in enumerate(records):
            if 'new_kind' not in r:result.append(r);continue
            path=root/'samples'/split/(hashlib.sha256(r['row']['id'].encode()).hexdigest()+'.pt');meta=path.with_suffix('.json')
            if meta.exists():
                item=read(meta);assert sha256_file(path)==item['sample_sha256']
            else:
                value=build(d,state,r,router,untrained);save_tensor(path,value)
                item=dict(row=value['row'],sample_file=str(path),sample_sha256=sha256_file(path),source_kind=r['new_kind'])
                save_json(meta,item)
            result.append(item)
            if (i+1)%16==0 or i+1==len(records):print(dict(stage='prepare',split=split,done=i+1,total=len(records)),flush=True)
        output[split]=result;save_json(root/'data-partial.json',dict(rows=output))
    assert parameter_digest(router.base)==before and parameter_digest(previous[3][7])==v1
    save_json(root/'data.json',dict(rows=output,query_history_split_overlap=0))
    save_json(root/'prepare-complete.json',dict(selection_summary=selection['summary'],data_sha256=sha256_file(root/'data.json'),protected_checks=d.check(state)))


def loss(state,model,value,row,target,mode):
    cfg=state[0];obs=value['observations']
    if len(obs['groups'])==1:
        z=sum(p.sum()*0 for p in model.parameters() if p.requires_grad)
        return dict(loss=z,calibration=z,frame=z,preservation=z,mean_delta=z,skipped=1,frame_competitors=0,gt_support=0.)
    p=obs['packs'][target];cp=value['proposals'][target];context=f.context_for(obs,target,mode,cfg)
    delta=f.corrections(model,cp,context,cfg['chunk_groups']);log=f.updated_log(state[3][3][6].base,p,cp,delta)
    cal,preserve=f.calibration_loss(log,cp,value['labels'][target]);absolute,info=frame_loss(state[3][3][6].base,p,log,obs['groups'],target,value['pose_pool'],row['truth_for_evaluation_only'])
    total=cal+cfg.get('joint_frame_weight',1.)*absolute+cfg['preservation_weight']*preserve
    return dict(loss=total,calibration=cal,frame=absolute,preservation=preserve,mean_delta=delta.abs().mean(),skipped=0,frame_competitors=0,gt_support=info['gt_support'])


@torch.no_grad()
def validate(d,state,model,arm,step):
    cfg,root,_,_=state;store=d.Store(state);rows=[];mode=arm.split('-')[-1]
    old_zero={r['id']:r for r in read(Path(cfg['parent_trial'])/'frame-cross/step-000.json')['rows']}
    records=read(root/'data.json')['rows']['validation']
    for i,r in enumerate(records):
        row=r['row'];value=store.get(r)
        if step==0:
            prediction=(dict(old_zero[row['id']]['prediction']) if 'sample_file' not in r else dict(value['zero_prediction']))
        else:prediction=d.infer(state,model,value,mode)
        prediction.update(pose_errors(prediction['estimated'],row['truth_for_evaluation_only']))
        prediction['current_error']=pose_errors(prediction['current_estimated'],row['truth_for_evaluation_only'])
        rows.append(dict(id=row['id'],reference=row['reference'],baseline=row['baseline'],v1=row['formal_v1'],prediction=prediction,truth_for_evaluation_only=row['truth_for_evaluation_only'],group=row['validation_group']))
        severe=(row['baseline']['success'] or row['formal_v1']['success']) and prediction['rte']>10
        if (i+1)%32==0 or i+1==len(records) or severe:
            summary=d.summarize(rows);by={g:d.summarize([x for x in rows if x['group']==g]) for g in {x['group'] for x in rows}}
            value=dict(rows=rows,summary=summary,by_group=by,completed=len(rows)==len(records),arm=arm,step=step,reused_prepared_zero=step==0,reused_exact_zero_control=step==0)
            save_json(root/arm/f'step-{step:03d}.json',value)
            print(dict(stage='registration',arm=arm,step=step,done=i+1,total=len(records),main=summary['success'],strict=summary['strict']),flush=True)
        if severe:
            save_json(root/'STOPPED.json',dict(arm=arm,step=step,row=rows[-1],reason=cfg['stop']));return None
    if step==0:save_json(root/'frame-cross/step-000.json',value)
    return summary


def preflight(d,state):
    cfg,root,_,previous=state;data=read(root/'data.json')['rows'];store=d.Store(state);model=graph(cfg)
    chosen=[r for r in data['train'] if r['row']['history']];chosen=[chosen[int(i)] for i in np.linspace(0,len(chosen)-1,8,dtype=int)]
    probes=[];before=parameter_digest(model);base_before=parameter_digest(previous[3][6].base);v1_before=parameter_digest(previous[3][7])
    for i,r in enumerate(chosen):
        target=i%(len(r['row']['history'])+1);term=loss(state,model,store.get(r),r['row'],target,'cross')
        cg=torch.autograd.grad(term['calibration'],model.residual.weight,retain_graph=True)[0]
        ag=torch.autograd.grad(term['frame'],model.residual.weight)[0]
        assert torch.isfinite(cg).all() and torch.isfinite(ag).all()
        probes.append(dict(id=r['row']['id'],target=target,cal_grad=float(cg.norm()),abs_grad=float(ag.norm()),gt_before=term['gt_support']))
    valid=[p for p in probes if p['abs_grad']>1e-9 and p['cal_grad']>0];assert len(valid)>=4
    cfg['joint_frame_weight']=float(np.clip(cfg['absolute_gradient_priority']*np.median([p['cal_grad']/p['abs_grad'] for p in valid]),*cfg['joint_gradient_scale_bounds']))
    # Five disposable updates on fixed TRAIN probes. No probe weights used later.
    probe=graph(cfg);optimizer=torch.optim.AdamW([p for p in probe.parameters() if p.requires_grad],lr=cfg['learning_rate'])
    for step in range(5):
        optimizer.zero_grad(set_to_none=True)
        for i,r in enumerate(chosen):
            term=loss(state,probe,store.get(r),r['row'],probes[i]['target'],'cross');(term['loss']/len(chosen)).backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(),1.);optimizer.step()
    with torch.no_grad():
        for i,r in enumerate(chosen):probes[i]['gt_after']=loss(state,probe,store.get(r),r['row'],probes[i]['target'],'cross')['gt_support']
    gains=[p['gt_after']-p['gt_before'] for p in probes if p['abs_grad']>1e-9]
    passed=np.mean(gains)>cfg['minimum_train_probe_gt_gain'] and sum(x>0 for x in gains)>=len(gains)/2
    assert parameter_digest(model)==before
    assert parameter_digest(previous[3][6].base)==base_before and parameter_digest(previous[3][7])==v1_before
    validation=[r for r in data['validation'] if r['row']['history']]
    for j in np.linspace(0,len(validation)-1,4,dtype=int):
        r=validation[j]
        for mode in ('within','cross'):
            predicted=d.infer(state,model,store.get(r),mode)
            assert predicted['estimated']==store.get(r)['observations']['v1_pose'],r['row']['id']
    save_json(root/'preflight.json',dict(status='passed' if passed else 'failed-absolute-support-not-increasing',probes=probes,
        joint_frame_weight=cfg['joint_frame_weight'],mean_gt_support_gain=float(np.mean(gains)),discarded_probe_optimizer_updates=5,
        probe_weights_used_for_training=False,eight_actual_zero_v1_replays=True,frozen_base_and_v1_parameters_unchanged=True,protected_checks=d.check(state)))
    assert passed,'Training-only absolute support gate failed; do not launch full training'
    # Same512 draws/targets for both arms; every natural training row appears once.
    rng=np.random.default_rng(cfg['seed']);order=rng.permutation(len(data['train'])).tolist();failed=[i for i,r in enumerate(data['train']) if not r['row']['baseline']['success']]
    order+=rng.choice(failed,cfg['updates']*cfg['accumulate']-len(order),replace=True).tolist();draws=[]
    for i,j in enumerate(order):
        r=data['train'][j];n=len(r['row']['history'])+1;k=int(hashlib.sha256(r['row']['id'].encode()).hexdigest()[:8],16)
        draws.append(dict(id=r['row']['id'],target=(i+k)%n))
    save_json(root/'training-order.json',dict(draws=draws,every_training_row_seen=True,extra_draws_from_training_failures_only=True))
    save_json(root/'plan.json',dict(config=cfg,preflight_sha256=sha256_file(root/'preflight.json'),inputs_sha256=sha256_file(root/'inputs.json'),
        data_sha256=sha256_file(root/'data.json'),order_sha256=sha256_file(root/'training-order.json'),
        checkpoint_selection='0/128/256; combined natural main,strict,fixed-original-success meanRTE/RRE,earlier ties. QCAT753 and Samford208 reported separately.',
        comparisons='Matched expanded training/absolute objective, cross vs within; old V6 is not a same-data/budget loss ablation.',
        qcat_not_training=True,qcat_is_previously_seen_development_validation=True,no_git_commit_or_push=True))
    print(read(root/'preflight.json'),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','prepare','preflight','train','check']);a=p.parse_args()
    if a.stage=='select':select();return
    d,state=setup()
    if a.stage=='prepare':prepare(d,state)
    elif a.stage=='preflight':preflight(d,state)
    elif a.stage=='train':d.train(state)
    else:print(dict(protected_checks=d.check(state)),flush=True)


if __name__=='__main__':main()
