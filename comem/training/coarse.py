import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from misc.utils import TrainingParams
from models.model_factory import model_factory


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_base(root, device='cuda'):
    root = Path(root)
    repo = root / 'third_party/HOTFLoc'
    config = root / 'config/hotfloc/cs-wild-places-eval.txt'
    model_config = repo / 'models/cfg_files/hotfloc++_cs-wild-places_stage2_cfg.txt'
    weights = repo / 'weights/hotfloc++_cs-wild-places_stage2_e60.ckpt'
    params = TrainingParams(str(config), str(model_config))
    base = model_factory(params)
    checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
    base.load_state_dict(checkpoint['model_state_dict'], strict=True)
    del checkpoint
    base.to(device).eval().requires_grad_(False)
    return base, params, {'weights_sha256': sha256_file(weights),
                          'model_config_sha256': sha256_file(model_config),
                          'data_config_sha256': sha256_file(config)}


def refine_coarse(base, query, reference, enhanced=None):
    query_features = query['features'].unsqueeze(0) if enhanced is None else enhanced
    reference_features = reference['features'].unsqueeze(0)
    q_mask = torch.zeros(query_features.shape[:2], dtype=torch.bool, device=query_features.device)
    r_mask = torch.zeros(reference_features.shape[:2], dtype=torch.bool, device=query_features.device)
    query_output, reference_output = base.coarse_feat_refiner[0](
        query['points'].unsqueeze(0), reference['points'].unsqueeze(0),
        query_features, reference_features, q_mask, r_mask)
    # Preserve the pinned baseline's normalization, including its dim=1 choice.
    return {'anc_feats_coarse': F.normalize(query_output, p=2, dim=1)[0],
            'pos_feats_coarse': F.normalize(reference_output, p=2, dim=1)[0]}


def memory_features(adapter, sample, mode='memory', history_order='original'):
    features = sample['query']['features'].unsqueeze(0)
    if mode == 'baseline':
        return features
    history = ([features] * len(sample['history']) if mode == 'current-only' else
               [item['features'].unsqueeze(0) for item in sample['history']])
    if history_order == 'reversed':
        history = history[::-1]
    # Current-only keeps the same writer-step count without reading past features.
    if mode not in ('memory', 'current-only'):
        raise ValueError('Unknown memory mode')
    memory = None
    for observation in history:
        memory = adapter.write(observation, memory)
    return adapter.read(features, memory)


def loss_inputs(prediction, labels):
    return {**prediction, 'gt_node_corr_indices': labels['indices'],
            'gt_node_corr_overlaps': labels['overlaps']}


def sample_to_device(sample, device='cuda'):
    def move(observation):
        return {name: value.to(device) for name, value in observation.items()}
    return {'id': sample['id'], 'history': [move(row) for row in sample['history']],
            'query': move(sample['query']), 'reference': move(sample['reference']),
            'labels': move(sample['labels'])}


def parameter_digest(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
