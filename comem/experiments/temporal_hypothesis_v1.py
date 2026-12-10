"""Immutable small-sample temporal hypothesis experiment and data identities."""
from collections import OrderedDict
import hashlib
from pathlib import Path
import numpy as np
import torch
from comem.experiments.samford import REPO,read
from comem.training.coarse import sha256_file

CONFIG=REPO/'config/hotfloc/temporal-hypothesis-selector-v1.json'


def key(source,ref):return hashlib.sha256((source+'\n'+ref).encode()).hexdigest()


def setup(check=True):
    c=read(CONFIG);root=Path(c['output']);p=read(root/'data-plan.json')
    if check:
        for section in ('sources','protected'):
            for name,h in p[section].items():assert sha256_file(name)==h,name
    return c,root,p


class Store:
    def __init__(self,c,p,split):
        self.c,self.p,self.split=c,p,split;self.loaded=OrderedDict();self.hashes={}
        if split=='development':
            old=read(Path(c['development_pool_source'])/'plan.json');manifest=read(old['config']['manifest']);candidates=read(Path(c['development_pool_source'])/'candidates.json')
            self.dataset=Path(manifest['processed_root']);self.cache=Path(old['config']['parent'])/'clouds';self.expected=candidates['source_cache_sha256'];self.cloud_hashes=candidates['source_cloud_sha256']
        else:
            meta=read(Path(c['source'])/'data'/split/'metadata.json');meta2=read('/output/hotfloc/global-descriptor-memory-v1/data/'+split+'-metadata.json')
            self.dataset=Path(c['samford_dataset']);self.cache=Path('/output/hotfloc/samford-v1/clouds');self.expected=meta['source_cache_sha256'];self.cloud_hashes=meta2['source_cloud_sha256_from_frozen_cache']
    def path(self,n):return self.cache/(hashlib.sha256((str(self.dataset)+'/'+n).encode()).hexdigest()+'.pt')
    def __call__(self,n):
        if n in self.loaded:self.loaded.move_to_end(n);return self.loaded[n]
        path=self.path(n)
        if str(path) not in self.hashes:
            self.hashes[str(path)]=sha256_file(path);assert self.hashes[str(path)]==self.expected[str(path)]
            assert sha256_file(self.dataset/n)==self.cloud_hashes[n]
        x=torch.load(str(path),mmap=True,weights_only=True,map_location='cpu')
        assert x['file']==n and x['provenance']==self.p['provenance'] and x['source_sha256']==self.cloud_hashes[n]
        self.loaded[n]=x
        if len(self.loaded)>48:self.loaded.popitem(last=False)
        return x


def obs_path(root,w):return root/'evidence'/w['split']/(str(w['index']).zfill(4)+'.pt')


def tensor_inputs(x):return {k:x[k].float() for k in ('beta','spectral','spatial','distance','ages')}


def load_package(root,split,device='cpu'):
    audit=read(root/'data'/split/'audit.json')
    for name,h in audit['files'].items():assert sha256_file(root/'data'/split/name)==h
    o=torch.load(str(root/'data'/split/'observations.pt'),weights_only=True,map_location=device)
    lab=torch.load(str(root/'data'/split/'labels.pt'),weights_only=True,map_location=device)
    return o,lab,read(root/'data'/split/'metadata.json')


def metrics(scores,labels):
    idx=scores.flatten(1).argmax(1);ids=torch.arange(len(idx),device=idx.device);known=labels['known'].flatten(1)[ids,idx]
    assert known.all(),'Unknown selected hypotheses must be evaluated, not counted as failed'
    good=labels['success'].flatten(1)[ids,idx];rte=labels['rte'].flatten(1)[ids,idx];rre=labels['rre'].flatten(1)[ids,idx];base=labels['baseline_success']
    return {'queries':len(idx),'main':int(good.sum()),'strict':int(((rte<1)&(rre<2)).sum()),'recovered':(good&~base).nonzero()[:,0].tolist(),
        'lost':(~good&base).nonzero()[:,0].tolist(),'severe_lost':(~good&base&(rte>10)).nonzero()[:,0].tolist(),
        'selected':idx.tolist(),'history_actions':int((idx//scores.shape[-1]>0).sum())}
