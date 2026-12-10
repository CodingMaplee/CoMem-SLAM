"""Causal candidate-ranker inputs, separate from offline supervision."""

from functools import lru_cache

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


@lru_cache(maxsize=2048)
def ranking_cloud(path):
    row = torch.load(path,map_location='cpu',weights_only=True)
    # Do not retain large original features or pose/label metadata in the network cache.
    return {'features':row['features'],'global':row['global']}


def pack_inputs(record, device='cuda', history_order='original'):
    query=ranking_cloud(record['query_cache'])
    refs=[ranking_cloud(p) for p in record['reference_cache']]
    features=pad_sequence([r['features'] for r in refs],batch_first=True)
    lengths=torch.tensor([len(r['features']) for r in refs])
    mask=torch.arange(features.shape[1])[None] >= lengths[:,None]
    history=[ranking_cloud(p)['features'].to(device) for p in record['history_cache']]
    if history_order=='reversed':history=history[::-1]
    elif history_order!='original':raise ValueError('Unknown history order')
    return {'features':query['features'].to(device),'history':history,
            'reference_features':features.to(device),'reference_mask':mask.to(device),
            'query_global':query['global'].to(device),
            'reference_globals':torch.stack([r['global'] for r in refs]).to(device),
            'msgv_scores':torch.tensor(record['msgv_scores'],device=device)}


def ranking_loss(scores, offline_coverage, temperature=.1):
    if scores.shape!=offline_coverage.shape or not torch.isfinite(offline_coverage).all():
        raise ValueError('Invalid offline ranking labels')
    target=F.softmax(offline_coverage/temperature,dim=-1)
    return -(target*F.log_softmax(scores,dim=-1)).sum()
