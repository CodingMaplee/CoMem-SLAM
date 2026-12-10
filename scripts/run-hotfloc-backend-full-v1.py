#!/usr/bin/env python3
"""Fixed original Top20/MSGV references, full-scene frozen GeoTransformer controls."""

import argparse
from collections import OrderedDict
import importlib.util
import json
from pathlib import Path
import pickle
import time

import numpy as np
from sklearn.neighbors import KDTree
import torch

from comem.evaluation.candidates import FrozenCloudCache, save_json
from comem.evaluation.temporal_alignment import pose_errors
from comem.experiments.exact_msgv import ExactFullPoolMSGV
from comem.experiments.geotransformer_controls import match_with_donors, retained_local_hypotheses
from comem.experiments.geotransformer_memory import coarse_pairs, model_inputs, predict_history, tensor_fingerprint
from comem.experiments.samford import REPO, SamfordRunner, read
from comem.models.memory_geotransformer_v1 import MemoryGeoTransformerV1
from comem.runtime.hypothesis_preserving_fusion import fuse_with_retained_hypotheses
from comem.runtime.joint_correspondence_evidence import fuse_correspondence_evidence
from comem.training.coarse import load_frozen_base, parameter_digest, sha256_file
from dataset.dataset_utils import make_eval_dataset_6DOF
from dataset.mulran.utils import relative_pose as mulran_relative_pose
from misc.torch_utils import set_seed
from misc.utils import TrainingParams
from models.model_factory import model_factory


CONFIG = REPO / 'config/hotfloc/geotransformer-full-benchmark-v1.json'
METHODS = ['baseline', 'untrained-history', 'untrained-local-one',
    'memory-42', 'memory-43', 'memory-44', 'capacity-42', 'temporal-off-42']


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, REPO / 'scripts' / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def checkpoints():
    root = Path('/output/hotfloc')
    result = {}
    for seed in (42, 43, 44):
        parent = root / 'geotransformer-memory-v1' if seed == 42 else root / 'geotransformer-memory-repeat-v2' / f'seed-{seed}'
        result[f'memory-{seed}'] = str(parent / 'memory/best.pt')
        if seed == 42:
            result['capacity-42'] = str(parent / 'current-only/best.pt')
    return result


def manifest(scene, cfg):
    source_hashes = {}
    if scene == 'samford':
        p = Path('/output/hotfloc/samford-v1/scene-index.json')
        j = read(p)
        source_hashes[str(p)] = sha256_file(p)
        rows = [{'id': name, 'history': j['full_history'][name],
                 'pose': j['observations'][name]['pose']} for name in j['query_files']]
        gallery = [{'id': n, 'pose': j['observations'][n]['pose']} for n in j['reference_files']]
        dataset = j['config']['dataset_root']
        scope = cfg['scope']
    elif scene == 'qcat':
        p = Path('/output/hotfloc/memory-retrieval-v2/qcat-index.json')
        j = read(p)
        source_hashes[str(p)] = sha256_file(p)
        old_data = Path('/output/hotfloc/geotransformer-memory-v1/qcat/data.json')
        source_hashes[str(old_data)] = sha256_file(old_data)
        histories = {r['id']: r['history'] for r in read(old_data)['rows']['validation']}
        rows = [{'id': n, 'history': histories[n], 'pose': pose} for n, pose in zip(j['query_files'], j['query_pose'])]
        gallery = [{'id': n, 'pose': p} for n, p in zip(j['database_files'], j['database_pose'])]
        dataset, scope = j['dataset_root'], 'Complete official QCAT population; previously inspected development scene.'
    else:
        name = {'riverside': 'Riverside', 'dcc': 'DCC', 'sejong': 'Sejong'}[scene]
        tables = {}
        for kind in ('query', 'database'):
            p = Path('/datasets/hotfloc/MulRan') / f'{name}_10.0_5_{kind}.pickle'
            with p.open('rb') as f:
                tables[kind] = pickle.load(f)[0]
            source_hashes[str(p)] = sha256_file(p)
        rows = []
        previous = []
        for _, row in tables['query'].items():
            t = int(Path(row['query']).stem) / 1e9
            if previous and (Path(previous[-1][0]).parent != Path(row['query']).parent
                    or t - previous[-1][1] > cfg['maximum_adjacent_history_gap_seconds']):
                previous = []
            rows.append({'id': row['query'], 'pose': np.asarray(row['pose']).tolist(),
                'history': [n for n, _ in previous[-cfg['memory_window']:]]})
            previous.append((row['query'], t))
        gallery = [{'id': row['query'], 'pose': np.asarray(row['pose']).tolist()} for row in tables['database'].values()]
        dataset = '/datasets/hotfloc/MulRan'
        scope = 'Full original sequence02 queries versus sequence01 map. Zero-shot Samford adapter transfer to the original MulRan three-level backbone; no new training.'
    expected = {'samford': (1309, 4528), 'qcat': (753, 369), 'riverside': (470, 603),
                'dcc': (307, 469), 'sejong': (3453, 3764)}[scene]
    if (len(rows), len(gallery)) != expected:
        raise ValueError(f'Official population differs: {len(rows)}/{len(gallery)} versus {expected}')
    for row in rows:
        for h in row['history']:
            if Path(h).parent != Path(row['id']).parent or float(Path(h).stem) >= float(Path(row['id']).stem):
                raise ValueError('Noncausal or cross-record history')
    # Train/validation membership is a reporting stratum, never a model input or query filter.
    if scene == 'samford':
        p = Path('/output/hotfloc/geotransformer-memory-v1/samford/data.json')
        source_hashes[str(p)] = sha256_file(p)
        old = read(p)['rows']
        membership = {r['id']: split for split, rr in old.items() for r in rr}
        touched = {n for rr in old.values() for r in rr for n in [r['id'], *r['history']]}
        for row in rows:
            row['adapter_query_membership'] = membership.get(row['id'], 'neither')
            row['adapter_observation_overlap'] = bool(set([row['id'], *row['history']]) & touched)
    return {'scene': scene, 'dataset_root': dataset, 'queries': rows, 'gallery': gallery,
            'source_sha256': source_hashes, 'scope': scope}


class Runner(SamfordRunner):
    def __init__(self, scene, data, out):
        set_seed(42)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.dataset = Path(data['dataset_root'])
        self.loaded = OrderedDict()
        self.urban = scene in ('riverside', 'dcc', 'sejong')
        if not self.urban:
            self.base, self.params, self.provenance = load_frozen_base(REPO)
        else:
            config = REPO / 'config/hotfloc/mulran-riverside-eval.txt'
            model_config = REPO / 'third_party/HOTFLoc/models/cfg_files/hotfloc++_mulran_stage2_cfg.txt'
            weight = REPO / 'third_party/HOTFLoc/weights/hotfloc++_mulran_stage2_e60.ckpt'
            self.params = TrainingParams(str(config), str(model_config))
            self.base = model_factory(self.params)
            loaded = torch.load(weight, map_location='cpu', weights_only=False)
            self.base.load_state_dict(loaded['model_state_dict'], strict=True)
            del loaded
            self.base.cuda().eval().requires_grad_(False)
            self.provenance = {'weights_sha256': sha256_file(weight), 'model_config_sha256': sha256_file(model_config),
                'data_config_sha256': sha256_file(config)}
        if self.params.gravity_align or self.params.remove_height_offset:
            raise ValueError('No pose-dependent input alignment permitted')
        cache = Path('/output/hotfloc/samford-v1/clouds') if scene == 'samford' else (
            Path('/output/hotfloc/memory-retrieval-v2/clouds') if scene == 'qcat' else out / 'clouds')
        self.cache = FrozenCloudCache(self.base, self.params, cache, self.provenance)


def load_adapter(r, cfg, path=None):
    model = MemoryGeoTransformerV1(r.base.coarse_feat_refiner[0], **cfg['model']).cuda().eval()
    before = parameter_digest(model.frozen)
    if path:
        state = torch.load(path, map_location='cpu', weights_only=True)['model']
        additions = {k: v for k, v in state.items() if not k.startswith('frozen.')}
        result = model.load_state_dict(additions, strict=False)
        if result.unexpected_keys or any(not k.startswith('frozen.') for k in result.missing_keys):
            raise ValueError('Memory adapter architecture mismatch')
    if before != parameter_digest(model.frozen) or before != parameter_digest(r.base.coarse_feat_refiner[0]):
        raise ValueError('A benchmark-specific frozen GeoTransformer was replaced')
    return model


def freeze(scene, smoke=False):
    cfg = read(CONFIG)
    out = Path(cfg['output']) / ('smoke-v2-' + scene if smoke else scene)
    out.mkdir(parents=True, exist_ok=True)
    data = manifest(scene, cfg)
    save_json(out / 'manifest.json', data)
    paths = checkpoints()
    protected = {p: sha256_file(p) for p in paths.values()}
    sources = ['scripts/run-hotfloc-backend-full-v1.py', 'config/hotfloc/geotransformer-full-benchmark-v1.json',
        'comem/experiments/exact_msgv.py', 'comem/models/memory_geotransformer_v1.py',
        'scripts/run-hotfloc-k04-holdout.py', 'comem/experiments/geotransformer_memory.py',
        'comem/experiments/geotransformer_controls.py', 'comem/runtime/hypothesis_preserving_fusion.py',
        'comem/runtime/joint_correspondence_evidence.py', 'third_party/HOTFLoc/dataset/base_datasets.py']
    plan = {'config': cfg, 'scene': scene, 'manifest_sha256': sha256_file(out / 'manifest.json'),
        'checkpoint_sha256': protected, 'checkpoints': paths, 'source_sha256': {n: sha256_file(REPO / n) for n in sources},
        'methods': METHODS, 'smoke': smoke, 'new_training': False,
        'gt_used_for_inference': False, 'estimated_pose_icp': False,
        'gt_protocols': ['raw-metadata', 'original-dataloader-gt-with-suite-configured-icp'],
        'same_original_top20_and_selected_reference_for_all_methods': True}
    p = out / 'plan.json'
    if p.exists() and read(p) != plan:
        raise ValueError('Frozen benchmark protocol changed; use a new experiment version')
    save_json(p, plan)
    return cfg, out, data, plan


def summarize(out, data, plan_sha, stopped=False):
    rows = [read(p) for p in sorted((out / 'registration').glob('*.json'))]
    result = {'completed_queries': len(rows), 'planned_queries': len(data['queries']), 'gallery': len(data['gallery']),
        'complete': len(rows) == len(data['queries']) and not stopped, 'stopped_severe_regression': stopped,
        'scope': data['scope'], 'plan_sha256': plan_sha, 'metrics': {}}
    for truth in ('raw', 'upstream_gt'):
        result['metrics'][truth] = {}
        populations = {'all': rows, 'original-common-retrieval-success': [r for r in rows if r['original_common_retrieval_success']],
            'original-5m-query-eligible': [r for r in rows if r['original_radius_query_eligible']]}
        if data['scene'] == 'samford':
            populations['adapter-observations-disjoint'] = [r for r in rows if not r['adapter_observation_overlap']]
            for split in ('train', 'validation', 'neither'):
                populations['adapter-query-' + split] = [r for r in rows if r['adapter_query_membership'] == split]
        for name, chosen in populations.items():
            stats = {}
            for method in METHODS:
                pp = [r['predictions'][method][truth] for r in chosen]
                base = [r['predictions']['baseline'][truth] for r in chosen]
                stats[method] = {'queries': len(pp), 'success': sum(p['success'] for p in pp),
                    'strict': sum(p['rte'] < 1 and p['rre'] < 2 for p in pp),
                    'recovered': sum(not b['success'] and p['success'] for b, p in zip(base, pp)),
                    'lost': sum(b['success'] and not p['success'] for b, p in zip(base, pp)),
                    'new_error_above10m': sum(b['success'] and p['rte'] > 10 for b, p in zip(base, pp)),
                    'mean_rte_all': float(np.mean([p['rte'] for p in pp])) if pp else None,
                    'median_rte_all': float(np.median([p['rte'] for p in pp])) if pp else None,
                    'mean_rre_all': float(np.mean([p['rre'] for p in pp])) if pp else None}
            result['metrics'][truth][name] = stats
    save_json(out / 'summary.json', result)
    return result


@torch.no_grad()
def run(scene, limit=None, smoke=False):
    cfg, out, data, plan = freeze(scene, smoke)
    if (out / 'STOPPED.json').exists():
        raise ValueError('Severe regression already recorded; user direction required')
    r = Runner(scene, data, out)
    fingerprint = parameter_digest(r.base)
    plan_sha = sha256_file(out / 'plan.json')
    models = {'untrained': load_adapter(r, cfg)}
    for name, path in plan['checkpoints'].items():
        models[name] = load_adapter(r, cfg, path)
    save_json(out / 'backbone.json', {'provenance': r.provenance,
        'original_geotransformer_sha256': parameter_digest(r.base.coarse_feat_refiner[0]),
        'fusion_radius_m': float(r.base.fine_matching.acceptance_radius),
        'upstream_gt_icp_enabled': bool(r.params.local.icp_eval),
        'adapter_load': 'Only non-frozen additions; original suite-specific GeoTransformer retained.'})
    gallery = [g['id'] for g in data['gallery']]
    descriptors = []
    for i, name in enumerate(gallery):
        descriptors.append(r.cloud(name)['global'].numpy())
        if (i + 1) % 128 == 0 or i + 1 == len(gallery):
            print(json.dumps({'stage': 'map-encode', 'scene': scene, 'done': i + 1, 'total': len(gallery)}), flush=True)
    tree = KDTree(np.stack(descriptors))
    reranker = ExactFullPoolMSGV(r.base, r.params)
    builder = module('full_backend_observations', 'run-hotfloc-k04-holdout.py').observations
    gallery_lookup = {g['id']: g for g in data['gallery']}
    solver = {'acceptance_radius': float(r.base.fine_matching.acceptance_radius),
        'history_mass': cfg['history_mass'], 'refinements': cfg['solver_refinements']}
    for i, q in enumerate(data['queries']):
        if limit is not None and i >= limit:
            break
        key = Path(q['id']).stem
        path = out / 'registration' / (key + '.json')
        if path.exists():
            if read(path)['plan_sha256'] != plan_sha:
                raise ValueError('Saved prediction protocol mismatch')
            continue
        tick = time.perf_counter()
        cloud = r.cloud(q['id'])
        _, ids = tree.query(cloud['global'].numpy()[None], k=cfg['top_k'])
        names = [gallery[j] for j in ids[0]]
        scores = reranker.scores(cloud, [r.cloud(n) for n in names])
        # Match the original evaluator's torch.sort tie behavior exactly.
        rank = torch.sort(scores, descending=True).indices.tolist()
        reference = names[rank[0]]
        relative = {}
        for h in q['history']:
            p = out / 'relative' / (Path(h).stem + '--' + key + '.json')
            if p.exists():
                rel = read(p)
                if rel['history'] != h or rel['current'] != q['id']:
                    raise ValueError('Cached relative-pose identity mismatch')
            else:
                pred = r.predict(h, q['id'])
                rel = {'history': h, 'current': q['id'], 'estimated': pred['estimated_transform'].cpu().tolist(),
                    'gt_in_prediction_inputs': False, 'backbone_provenance': r.provenance}
                save_json(p, rel)
            relative[h] = rel
        observed = builder(r, {'query': q['id'], 'history': q['history']}, reference, cfg['budget'], relative)
        if r.urban:
            for h in observed['histories']:
                h['age_seconds'] *= 1e-9
        before = tensor_fingerprint(observed['baseline'])
        current = {k: v.numpy() for k, v in observed['baseline'].items()}
        untrained, local = [], []
        for h in observed['histories']:
            output = models['untrained'](**model_inputs(observed, h, 'memory'))
            pairs = coarse_pairs(r.base, output, h['memory']['source'], observed['reference'], cfg['budget']['coarse_pairs'])
            group, captured = match_with_donors(r.base, observed, h, 'memory', pairs, output, capture_local=True)
            untrained.append(group)
            local.append(captured)
        retained = [('retained-untrained-' + g['id'], g['estimated']) for g in untrained]
        starts = retained_local_hypotheses(observed['histories'], local, 1)
        predictions = {'baseline': {'estimated': current['estimated'].tolist()}}
        for name, result in [('untrained-history', fuse_correspondence_evidence(current, untrained, **solver)),
                             ('untrained-local-one', fuse_with_retained_hypotheses(current, untrained, starts, **solver))]:
            predictions[name] = {'estimated': result['estimated'].tolist(), 'selected': result['selected']}
        for name in METHODS[3:]:
            model = models['memory-42'] if name == 'temporal-off-42' else models[name]
            mode = 'current-only' if name == 'capacity-42' else 'memory'
            groups = [predict_history(r.base, model, observed, h, mode, cfg['budget']['coarse_pairs'],
                enable_temporal=name != 'temporal-off-42') for h in observed['histories']]
            result = fuse_with_retained_hypotheses(current, groups, retained, **solver)
            predictions[name] = {'estimated': result['estimated'].tolist(), 'selected': result['selected']}
        if tensor_fingerprint(observed['baseline']) != before:
            raise ValueError('Original current-branch evidence changed')
        # All predictions are final before any evaluation poses or GT-refinement outputs are read.
        qpose, rpose = np.asarray(q['pose']), np.asarray(gallery_lookup[reference]['pose'])
        truth = mulran_relative_pose(qpose, rpose) if r.urban else np.linalg.inv(rpose) @ qpose
        gt_data = make_eval_dataset_6DOF(r.params, {0: {'query': q['id'], 'pose': qpose}},
            {0: {'query': reference, 'pose': rpose}}, [(0, 0)])
        refined = gt_data[0][-1].numpy().astype(np.float64)
        for p in predictions.values():
            p['raw'] = pose_errors(p['estimated'], truth)
            p['upstream_gt'] = pose_errors(p['estimated'], refined)
        qxy = qpose[:2, 3]
        distance = lambda n: float(np.linalg.norm(qxy - np.asarray(gallery_lookup[n]['pose'])[:2, 3]))
        nearest_xy = min(distance(n) for n in gallery)
        radius = 5.0 if r.urban else 30.0
        row = {'id': q['id'], 'reference': reference, 'history': q['history'],
            'top20': names, 'msgv_scores': scores.tolist(), 'original_msgv_order': rank,
            'predictions': predictions, 'truth_for_evaluation_only': truth.tolist(), 'upstream_truth_for_evaluation_only': refined.tolist(),
            'upstream_gt_icp_enabled': bool(r.params.local.icp_eval),
            'original_common_retrieval_success': distance(names[0]) <= r.params.local.max_eval_threshold and distance(reference) <= r.params.local.max_eval_threshold,
            'original_radius_query_eligible': nearest_xy <= radius,
            'nearest_reference_xy_m': nearest_xy, 'baseline_evidence_sha256': before,
            'plan_sha256': plan_sha, 'seconds': time.perf_counter() - tick,
            **{k: q[k] for k in ('adapter_query_membership', 'adapter_observation_overlap') if k in q}}
        save_json(path, row)
        severe = [name for name in ('memory-42', 'memory-43', 'memory-44') for truth_name in ('raw', 'upstream_gt')
            if predictions['baseline'][truth_name]['success'] and predictions[name][truth_name]['rte'] > 10]
        print(json.dumps({'stage': 'registration', 'scene': scene, 'done': i + 1, 'total': len(data['queries']),
            'seconds': round(row['seconds'], 2), 'upstream_gt_success': {m: p['upstream_gt']['success'] for m, p in predictions.items()},
            'severe': sorted(set(severe))}), flush=True)
        if severe:
            save_json(out / 'STOPPED.json', {'id': q['id'], 'reason': 'memory-original-success-regression-above10m',
                'methods': sorted(set(severe)), 'completed': i + 1, 'plan_sha256': plan_sha})
            summarize(out, data, plan_sha, stopped=True)
            return
        if (i + 1) % 16 == 0:
            summarize(out, data, plan_sha)
    if parameter_digest(r.base) != fingerprint:
        raise ValueError('Original backbone parameters changed')
    result = summarize(out, data, plan_sha)
    if result['complete']:
        save_json(out / 'run-complete.json', {'status': 'passed', 'queries': len(data['queries']), 'plan_sha256': plan_sha,
            'original_backbone_unchanged': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'run', 'summary'])
    parser.add_argument('--scene', choices=['qcat', 'samford', 'riverside', 'dcc', 'sejong'], required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.stage == 'run':
        run(args.scene, args.limit, args.smoke)
    else:
        cfg, out, data, plan = freeze(args.scene, args.smoke)
        if args.stage == 'summary':
            print(json.dumps(summarize(out, data, sha256_file(out / 'plan.json')), indent=2))
        else:
            print(json.dumps({'scene': args.scene, 'queries': len(data['queries']), 'gallery': len(data['gallery'])}))
