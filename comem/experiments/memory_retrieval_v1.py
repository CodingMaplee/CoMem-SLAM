"""Frozen data/protocol helpers for the reference-conditioned memory retriever."""

import csv
from pathlib import Path

import numpy as np
import torch

from comem.evaluation.candidates import save_json
from comem.experiments.samford import REPO, read, save_tensor
from comem.training.coarse import sha256_file


CONFIG = REPO/'config/hotfloc/memory-retriever-v1.json'


def freeze():
    cfg = read(CONFIG); root = Path(cfg['output']); parent = Path(cfg['parent']); geo = Path(cfg['geometry']); multi = Path(cfg['multiscene'])
    if read(geo/'verification.json')['status'] != 'passed' or read(cfg['development_verification'])['status'] != 'passed':
        raise ValueError('Verified train/development labels are required')
    old = read(parent/'plan.json'); protected = [CONFIG, parent/'plan.json', Path(old['config']['source_train_validation']),
        geo/'plan.json', geo/'verification.json', geo/'export/pair-labels.csv',
        Path(cfg['development_verification']), multi/'plan.json', multi/'summary.json', Path(cfg['expanded_gallery'])/'geometry.npz',
        Path('/output/hotfloc/memory-ranking-v4-real-data/dataset-index.json')]
    for split in ('train', 'validation'):
        protected += [parent/'data'/(split+s) for s in ('-observations.pt', '-metadata.json', '-audit.json')]
        protected += [geo/split/'geometry.npz', geo/split/'geometry-manifest.json']
    for group in read(multi/'summary.json')['groups']:
        protected += [multi/group/n for n in ('observations.pt', 'geometry.npz', 'metadata.json', 'native-pair-labels.json')]
    sources = ['comem/models/memory_retriever_v1.py', 'comem/training/retrieval.py',
        'comem/experiments/memory_retrieval_v1.py', 'scripts/run-hotfloc-memory-retriever-v1.py', 'tests/test_memory_retriever.py']
    plan = {'config': cfg, 'sources': {p: sha256_file(REPO/p) for p in sources}, 'protected': {str(p): sha256_file(p) for p in protected},
        'inference_inputs': ['current', 'history', 'ages', 'valid', 'gallery'], 'test_feature_label_prediction_files_loaded': False,
        'v04_accessed': False, 'scope': cfg['scope']}
    path = root/'plan.json'
    if path.exists() and read(path) != plan: raise ValueError('Frozen memory retrieval protocol changed; create a new version')
    save_json(path, plan); return cfg, root


def prepare():
    cfg, root = freeze()
    if (root/'data/complete.json').exists():
        for condition in read(root/'data/complete.json')['conditions']: load(root, condition)
        return
    parent, geo, multi = Path(cfg['parent']), Path(cfg['geometry']), Path(cfg['multiscene'])
    old = read(read(parent/'plan.json')['config']['source_train_validation'])
    with (geo/'export/pair-labels.csv').open() as f: pairs = list(csv.DictReader(f))
    conditions = {}; source_sets = {}
    for split in ('train', 'validation'):
        meta = read(parent/'data'/(split+'-metadata.json')); o = torch.load(parent/'data'/(split+'-observations.pt'), weights_only=True, map_location='cpu')
        with np.load(geo/split/'geometry.npz') as z: geometry = torch.from_numpy(z['class'].copy())
        shape = geometry.shape; native = torch.zeros(shape, dtype=torch.int8); qi = {r['query']: i for i, r in enumerate(meta['queries'])}; gi = {n: j for j, n in enumerate(meta['gallery'])}
        for p in pairs:
            if p['split'] != split: continue
            i, j = qi[p['id']], gi[p['reference']]
            if int(geometry[i, j]) != int(p['geometry_class']): raise ValueError('Geometry/native CSV identities differ')
            native[i, j] = 1 if p['original_registration_success'] == 'True' else -1
        baseline = torch.zeros(shape[0], dtype=torch.bool); reference = torch.full((shape[0],), -1, dtype=torch.long)
        for r in old['rows'][split]:
            i = qi[r['id']]; reference[i] = gi[r['reference']]; baseline[i] = r['baseline']['success']
            if (native[i, reference[i]] == 1).item() != bool(baseline[i]): raise ValueError('Baseline label changed')
        conditions[split] = (o, {'geometry': geometry, 'native': native, 'baseline_success': baseline,
            'baseline_reference': reference, 'protected_reference': torch.where(baseline, reference, -1)},
            {'queries': meta['queries'], 'gallery': meta['gallery'], 'source_cache_sha256': meta['source_cache_sha256']})
        source_sets[split] = {n for r in meta['queries'] for n in [r['query'], *r['history']]}
    if source_sets['train'] & source_sets['validation']: raise ValueError('Query/history overlap')
    vo, vl, vm = conditions['validation']; to, _, tm = conditions['train']
    with np.load(Path(cfg['expanded_gallery'])/'geometry.npz') as z: eg = torch.from_numpy(z['class'].copy())
    en = torch.zeros_like(eg); en[:, :vl['native'].shape[1]] = vl['native']
    conditions['validation-expanded-gallery'] = ({**vo, 'gallery': torch.cat((vo['gallery'], to['gallery']))},
        {**vl, 'native': en, 'geometry': eg}, {**vm, 'gallery': vm['gallery']+tm['gallery'],
            'source_cache_sha256': {**vm['source_cache_sha256'], **tm['source_cache_sha256']}})
    legacy = read('/output/hotfloc/memory-ranking-v4-real-data/dataset-index.json')
    for group in read(multi/'summary.json')['groups']:
        folder = multi/group; meta = read(folder/'metadata.json'); o = torch.load(folder/'observations.pt', weights_only=True, map_location='cpu')
        if {n for r in meta['queries'] for n in [r['query'], *r['history']]} & source_sets['train']: raise ValueError('Extra development input overlaps training')
        with np.load(folder/'geometry.npz') as z: geometry = torch.from_numpy(z['class'].copy())
        native = torch.zeros_like(geometry); qi = {r['query']: i for i, r in enumerate(meta['queries'])}; gi = {n: j for j, n in enumerate(meta['gallery'])}
        pp = read(folder/'native-pair-labels.json')['rows']
        for r in pp: native[qi[r['id']], gi[r['reference']]] = 1 if r['success'] else -1
        baseline = torch.zeros(len(qi), dtype=torch.bool); reference = torch.zeros(len(qi), dtype=torch.long)
        for row in legacy['splits']['validation']:
            if row['condition'] != group: continue
            own = [p for p in pp if p['id'] == row['query']]
            selected = own[int(np.argmax(row['msgv_scores']))]; i = qi[row['query']]
            reference[i] = gi[selected['reference']]; baseline[i] = selected['success']
        if int(baseline.sum()) != read(multi/'summary.json')['groups'][group]['original_archived_msgv_selected_successes']:
            raise ValueError('Legacy selected baseline differs')
        conditions[group] = (o, {'geometry': geometry, 'native': native, 'baseline_success': baseline,
            'baseline_reference': reference, 'protected_reference': torch.where(baseline, reference, -1)}, meta)
    audit = {}
    for condition, (o, labels, meta) in conditions.items():
        if set(o) != {'current', 'history', 'ages', 'valid', 'gallery'}: raise ValueError('Unexpected inference input key')
        if not (labels['geometry'].shape == labels['native'].shape == (len(o['current']), len(o['gallery']))): raise ValueError('Label dimensions differ')
        if (labels['native'][labels['geometry'] == -1] == 1).any(): raise ValueError('An actual success became a geometry negative')
        directory = root/'data'/condition
        save_tensor(directory/'observations.pt', o); save_tensor(directory/'labels.pt', labels); save_json(directory/'metadata.json', meta)
        item = {'queries': len(o['current']), 'gallery': len(o['gallery']), 'known_native_pairs': int((labels['native'] != 0).sum()),
            'queries_with_native_positive': int((labels['native'] == 1).any(1).sum()), 'original_selected_successes': int(labels['baseline_success'].sum()),
            'causal_history_queries': int(o['valid'].any(1).sum()), 'inference_input_keys': list(o),
            'files': {n: sha256_file(directory/n) for n in ('observations.pt', 'labels.pt', 'metadata.json')}, 'plan_sha256': sha256_file(root/'plan.json')}
        save_json(directory/'audit.json', item); audit[condition] = item
    save_json(root/'data/complete.json', {'conditions': audit, 'train_validation_source_overlap': 0, 'test_or_v04_loaded': False})
    print({'stage': 'prepared', 'conditions': {k: {n: v[n] for n in ('queries', 'gallery', 'known_native_pairs', 'original_selected_successes')} for k, v in audit.items()}}, flush=True)


def load(root, condition, device='cpu'):
    directory = Path(root)/'data'/condition; audit = read(directory/'audit.json')
    for name, digest in audit['files'].items():
        if sha256_file(directory/name) != digest: raise ValueError('Prepared memory retrieval data changed')
    return (torch.load(directory/'observations.pt', weights_only=True, map_location=device),
        torch.load(directory/'labels.pt', weights_only=True, map_location=device), read(directory/'metadata.json'))


def order(scores, top_k=20):
    return torch.argsort(scores, dim=1, descending=True, stable=True)[:, :top_k]


def measures(indices, labels):
    geom = (labels['geometry'] == 1).gather(1, indices); native = labels['native'].gather(1, indices)
    lo = (native == 1).any(1); hi = lo | (native == 0).any(1); use = labels['protected_reference'] >= 0
    retained = (indices == labels['protected_reference'][:, None]).any(1)
    return {'queries': len(indices), 'geometry_positive_recall20_count': int(geom.any(1).sum()),
        'known_native_oracle_lower_count': int(lo.sum()), 'known_native_oracle_upper_count': int(hi.sum()),
        'original_success_reference_retained_count': int(retained[use].sum()), 'original_success_reference_total': int(use.sum()),
        'oracle_is_not_msgv_selected_success': True}
