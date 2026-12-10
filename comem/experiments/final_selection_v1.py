"""Immutable MSGV final-selection observations; outcomes remain separate."""

import csv
from pathlib import Path

import torch

from comem.evaluation.candidates import save_json
from comem.experiments.memory_retrieval_v1 import load
from comem.experiments.samford import REPO, read, save_tensor
from comem.training.coarse import sha256_file


CONFIG = REPO/'config/hotfloc/final-memory-selector-v1.json'
INPUT_KEYS = ('current', 'history', 'ages', 'valid', 'references', 'beta', 'spectral', 'spatial', 'retrieval')


def freeze():
    cfg = read(CONFIG); root = Path(cfg['output']); parent = Path(cfg['parent'])
    ep = read(root/'evidence-plan.json')
    if ep['config'] != cfg: raise ValueError('Evidence/config mismatch')
    for section in ('sources', 'protected'):
        for filename, digest in ep[section].items():
            if sha256_file(filename) != digest: raise ValueError('Original evidence source changed')
    workers = [root/'evidence-workers'/f'{i}.json' for i in range(cfg['evidence_shards'])]
    if any(not p.exists() for p in workers): raise ValueError('Original MSGV evidence extraction is incomplete')
    for p in workers:
        v = read(p)
        if v['status'] != 'passed' or v['evidence_plan_sha256'] != sha256_file(root/'evidence-plan.json'):
            raise ValueError('Evidence worker identity differs')
    protected = [root/'evidence-plan.json', *workers, Path(cfg['geometry'])/'export/pair-labels.csv']
    protected += [Path(cfg['multiscene'])/c/'native-pair-labels.json' for c in cfg['conditions'] if c.startswith('natural-')]
    sources = ['comem/models/final_memory_selector_v1.py', 'comem/training/final_selection.py',
               'comem/experiments/final_selection_v1.py', 'scripts/run-hotfloc-final-selector-v1.py', 'tests/test_final_memory_selector.py']
    plan = {'config': cfg, 'evidence_plan_sha256': sha256_file(root/'evidence-plan.json'),
            'sources': {str(REPO/p): sha256_file(REPO/p) for p in sources},
            'protected': {str(p): sha256_file(p) for p in protected}, 'inference_keys': list(INPUT_KEYS),
            'train_query_source': 'Samford352 only; query/history separated from Samford208 and old forest44',
            'test_or_v04_loaded': False}
    dest = root/'plan.json'
    if dest.exists() and read(dest) != plan: raise ValueError('Frozen final-selection training protocol changed')
    save_json(dest, plan); return cfg, root, parent


def native_outcomes(cfg):
    result = {}
    with (Path(cfg['geometry'])/'export/pair-labels.csv').open() as handle:
        for row in csv.DictReader(handle):
            result[(row['id'], row['reference'])] = (row['original_registration_success'] == 'True', float(row['rte']), float(row['rre']))
    for c in cfg['conditions']:
        if not c.startswith('natural-'): continue
        for row in read(Path(cfg['multiscene'])/c/'native-pair-labels.json')['rows']:
            result[(row['id'], row['reference'])] = (row['success'], row['rte'], row['rre'])
    return result


def prepare():
    cfg, root, parent = freeze(); outcomes = native_outcomes(cfg); identities = {}; summaries = {}
    for condition in cfg['conditions']:
        obs, labels, meta = load(parent, condition)
        orders = torch.load(parent/'retrieval'/(condition+'-top20.pt'), weights_only=True, map_location='cpu')['baseline']
        scores = torch.load(parent/'retrieval'/(condition+'-scores.pt'), weights_only=True, map_location='cpu')['baseline']
        evidence = []; hashes = {}; rows = []; errors = []
        for i, query in enumerate(meta['queries']):
            path = root/'evidence'/condition/f'{i:04d}.pt'; item = torch.load(path, weights_only=True, map_location='cpu')
            refs = [meta['gallery'][j] for j in orders[i].tolist()]
            if item['query'] != query['query'] or item['references'] != refs or item['gt_in_feature_inputs'] or item['evidence_plan_sha256'] != sha256_file(root/'evidence-plan.json'):
                raise ValueError('Original MSGV extraction identity differs')
            evidence.append(item); hashes[str(path)] = sha256_file(path)
            expected = [outcomes[(query['query'], n)] for n in refs]; errors.append(expected)
            rows.append({'query': query['query'], 'history': query['history'], 'references': refs})
        observations = {k: obs[k] for k in ('current', 'history', 'ages', 'valid')}
        observations.update({'references': obs['gallery'][orders], 'beta': torch.stack([v['beta'] for v in evidence]),
            'spectral': torch.stack([v['spectral'] for v in evidence]), 'spatial': torch.stack([v['spatial'] for v in evidence]),
            'retrieval': scores.gather(1, orders)})
        native = labels['native'].gather(1, orders)
        if (native == 0).any(): raise ValueError('This fixed originalTop20 package must have all native pair outcomes')
        actual = torch.tensor([[v[0] for v in row] for row in errors], dtype=torch.bool)
        if not torch.equal(actual, native == 1): raise ValueError('Independent native outcomes mismatch')
        original = observations['beta'].argmax(1)
        if not torch.equal(orders.gather(1, original[:, None])[:, 0], labels['baseline_reference']): raise ValueError('Original winner changed')
        out = {'native': native, 'geometry': labels['geometry'].gather(1, orders), 'original_success': labels['baseline_success'],
               'original_selected': original, 'rte': torch.tensor([[v[1] for v in row] for row in errors], dtype=torch.float64),
               'rre': torch.tensor([[v[2] for v in row] for row in errors], dtype=torch.float64)}
        if not torch.equal(actual[torch.arange(len(actual)), original], out['original_success']): raise ValueError('Original success mismatch')
        informative = (native == 1).any(1) & (native == -1).any(1)
        directory = root/'data'/condition; save_tensor(directory/'observations.pt', observations); save_tensor(directory/'labels.pt', out)
        save_json(directory/'metadata.json', {'condition': condition, 'queries': rows, 'source_cache_sha256': meta['source_cache_sha256']})
        audit = {'queries': len(rows), 'candidates': 20, 'native_known_pairs': int((native != 0).sum()),
                 'original_successes': int(out['original_success'].sum()), 'informative_pools': int(informative.sum()),
                 'recoverable_original_failures': int(((native == 1).any(1) & ~out['original_success']).sum()),
                 'all_failure_pools': int((~(native == 1).any(1)).sum()), 'inference_keys': list(observations),
                 'evidence_sha256': hashes, 'plan_sha256': sha256_file(root/'plan.json'),
                 'files': {n: sha256_file(directory/n) for n in ('observations.pt', 'labels.pt', 'metadata.json')}}
        save_json(directory/'audit.json', audit); summaries[condition] = {k: v for k, v in audit.items() if k not in ('files', 'evidence_sha256')}
        identities[condition] = {n for r in rows for n in [r['query'], *r['history']]}
        print({'stage': 'package', 'condition': condition, **summaries[condition]}, flush=True)
    for condition in identities:
        if condition != 'train' and identities[condition] & identities['train']: raise ValueError('Query/history leakage')
    save_json(root/'data/complete.json', {'conditions': summaries, 'train_development_query_history_overlap': 0,
        'plan_sha256': sha256_file(root/'plan.json'), 'test_or_v04_loaded': False})


def load_package(root, condition, device='cpu'):
    directory = Path(root)/'data'/condition; audit = read(directory/'audit.json')
    for filename, digest in audit['files'].items():
        if sha256_file(directory/filename) != digest: raise ValueError('Final selector package changed')
    o = torch.load(directory/'observations.pt', weights_only=True, map_location=device)
    if set(o) != set(INPUT_KEYS): raise ValueError('Unexpected inference input')
    return o, torch.load(directory/'labels.pt', weights_only=True, map_location=device), read(directory/'metadata.json')


def metrics(scores, labels):
    selected = scores.argmax(1); rows = torch.arange(len(selected), device=selected.device)
    known = labels['native'][rows, selected] != 0
    if not known.all(): raise ValueError('Cannot count unknown outcomes as failures')
    success = labels['native'][rows, selected] == 1; before = labels['original_success']
    rte, rre = labels['rte'][rows, selected], labels['rre'][rows, selected]
    return {'queries': len(selected), 'main': int(success.sum()), 'strict': int(((rte < 1) & (rre < 2)).sum()),
            'recovered': (success & ~before).nonzero()[:, 0].cpu().tolist(), 'lost': (~success & before).nonzero()[:, 0].cpu().tolist(),
            'severe_lost': (~success & before & (rte > 10)).nonzero()[:, 0].cpu().tolist(),
            'selected': selected.cpu().tolist(), 'rte_median': float(rte.median()), 'rre_median': float(rre.median())}
