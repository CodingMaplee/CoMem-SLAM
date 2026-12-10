"""Disk-backed inputs and immutable protocol for reference-only memory selection."""
from collections import OrderedDict
import hashlib
from pathlib import Path
import numpy as np
import torch
from comem.experiments.samford import REPO,read
from comem.training.coarse import sha256_file

CONFIG=REPO/'config/hotfloc/history-reference-selector-v1.json'


def key(a,b):return hashlib.sha256((a+'\n'+b).encode()).hexdigest()


def setup():
    c=read(CONFIG);r=Path(c['output']);p=read(r/'data-plan.json')
    for section in ('sources','protected'):
        for name,h in p[section].items():assert sha256_file(name)==h,name
    return c,r,p


class Store:
    def __init__(self,p,split):
        self.cfg=p['stores'][split];self.provenance=p['provenance'];self.loaded=OrderedDict();self.hashes={};self.cloud_hashes={}
        self.dataset=Path(self.cfg['dataset']);self.cache=Path(self.cfg['cache'])
    def path(self,n):return self.cache/(hashlib.sha256((str(self.dataset)+'/'+n).encode()).hexdigest()+'.pt')
    def __call__(self,n):
        if n in self.loaded:self.loaded.move_to_end(n);return self.loaded[n]
        path=self.path(n)
        if str(path) not in self.hashes:
            h=sha256_file(path)
            if self.cfg['expected_cache']:assert self.cfg['expected_cache'][str(path)]==h
            self.hashes[str(path)]=h;self.cloud_hashes[n]=sha256_file(self.dataset/n)
            assert self.cloud_hashes[n]==self.cfg['expected_cloud'][n]
        x=torch.load(str(path),weights_only=True,mmap=True,map_location='cpu')
        assert x['file']==n and x['source_sha256']==self.cloud_hashes[n] and x['provenance']==self.provenance
        self.loaded[n]=x
        if len(self.loaded)>48:self.loaded.popitem(last=False)
        return x


def evidence_path(root,w):return root/'evidence'/w['split']/(str(w['index']).zfill(4)+'.pt')


def load_package(root,split,device='cpu'):
    folder=root/'data'/split;a=read(folder/'audit.json')
    for name,h in a['files'].items():assert sha256_file(folder/name)==h
    return (torch.load(str(folder/'observations.pt'),weights_only=True,map_location=device),
            torch.load(str(folder/'labels.pt'),weights_only=True,map_location=device),read(folder/'metadata.json'))


def metrics(scores,labels):
    j=scores.argmax(1);i=torch.arange(len(j),device=j.device)
    assert labels['known'][i,j].all()
    good=labels['success'][i,j];rte=labels['rte'][i,j];rre=labels['rre'][i,j];before=labels['baseline_success']
    return {'queries':len(j),'main':int(good.sum()),'strict':int(((rte<1)&(rre<2)).sum()),
            'recovered':(good&~before).nonzero()[:,0].tolist(),'lost':(~good&before).nonzero()[:,0].tolist(),
            'severe_original20':(labels['original20_success']&~good&(rte>10)).nonzero()[:,0].tolist(),'selected':j.tolist()}
