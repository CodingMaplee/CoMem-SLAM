#!/usr/bin/env python3
"""Independent GeoTransformer history branch: frozen protocol, paired training and evaluation."""

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from comem.evaluation.candidates import save_json
from comem.evaluation.registration import aggregate, paired_outcomes
from comem.evaluation.temporal_alignment import pose_errors
from comem.experiments.samford import REPO, SamfordRunner, read, save_tensor
from comem.experiments.cross_scene_memory import FrozenForestRunner
from comem.experiments.geotransformer_memory import (prepare_observations, model_inputs, loss_for,
    predict_history, tensor_fingerprint, INPUT_KEYS)
from comem.models.memory_geotransformer_v1 import MemoryGeoTransformerV1
from comem.runtime.joint_correspondence_evidence import fuse_correspondence_evidence
from comem.training.coarse import sha256_file, parameter_digest
from misc.torch_utils import set_seed


CONFIG = REPO/'config/hotfloc/geotransformer-memory-v1.json'
SOURCES = ['scripts/run-hotfloc-geotransformer-memory.py', 'comem/models/memory_geotransformer_v1.py',
    'comem/experiments/geotransformer_memory.py', 'comem/runtime/joint_correspondence_evidence.py',
    'comem/experiments/samford.py', 'comem/experiments/cross_scene_memory.py',
    'comem/runtime/geometry_budget.py', 'comem/training/coarse.py',
    'comem/training/fine_memory.py', 'comem/training/geometry_supervision.py',
    'third_party/HOTFLoc/models/hotformerloc_metric_loc.py',
    'third_party/HOTFLoc/models/layers/local_global_registration.py',
    'third_party/HOTFLoc/libs/geotransformer/geotransformer/modules/geotransformer/geotransformer.py',
    'third_party/HOTFLoc/libs/geotransformer/geotransformer/modules/geotransformer/superpoint_matching.py',
    'third_party/HOTFLoc/libs/geotransformer/geotransformer/modules/transformer/conditional_transformer.py',
    'third_party/HOTFLoc/libs/geotransformer/geotransformer/modules/registration/matching.py',
    'third_party/HOTFLoc/libs/geotransformer/geotransformer/modules/sinkhorn/learnable_sinkhorn.py',
    'third_party/HOTFLoc/libs/geotransformer/geotransformer/modules/ops/pointcloud_partition.py']


def runner_for(scene):
    if scene == 'samford':
        return SamfordRunner()
    config = read(REPO/'config/hotfloc/cross-scene-hard-validation-v1.json')
    return FrozenForestRunner(read(config['index']), config['cache'])


def source_rows(cfg, scene):
    if scene == 'samford':
        return read(Path(cfg['samford_source'])/'data-summary.json')['rows']
    return {'validation': read(Path(cfg['qcat_source'])/'data.json')['rows']}


def freeze(cfg, root):
    protected = [Path(cfg['samford_source'])/p for p in ('training-plan.json', 'training-summary.json', 'evaluation.json')]
    protected += [Path(cfg['qcat_source'])/p for p in ('plan.json', 'evaluation.json', 'recovery-audit.json')]
    previous = root.parent/'fine-temporal-memory-v1'
    protected += [previous/p for p in ('plan.json', 'training.json', 'samford/evaluation.json',
                                        'qcat/partial-evaluation.json', 'severe-trace.json')]
    data_paths = [Path(cfg['samford_source'])/'data-summary.json', Path(cfg['qcat_source'])/'data.json']
    plan = {'config': cfg, 'config_sha256': sha256_file(CONFIG),
        'sources': {p: sha256_file(REPO/p) for p in SOURCES},
        'protected': {str(p): sha256_file(p) for p in protected},
        'data_sources': {str(p): sha256_file(p) for p in data_paths},
        'original_current_encoder_and_matching_frozen': True, 'original_current_correspondences_retained': True,
        'qcat_used_for_training_or_selection': False, 'new_downloads': False, 'external_odometry': False}
    path = root/'plan.json'
    if path.exists() and read(path) != plan:
        raise ValueError('Frozen independent-branch experiment changed; create a new version')
    save_json(path, plan)
    return sha256_file(path)


def check_plan(root):
    plan = read(root/'plan.json')
    if sha256_file(CONFIG) != plan['config_sha256']:
        raise ValueError('Frozen configuration changed')
    for section in ('sources', 'protected', 'data_sources'):
        for name, digest in plan[section].items():
            if sha256_file(REPO/name if section == 'sources' else name) != digest:
                raise ValueError('Protected source or artifact changed: '+name)
    return sha256_file(root/'plan.json')


def path_for(root, scene, row):
    return root/scene/'samples'/row['split']/(Path(row['id']).stem+'.pt')


def create_model(runner, cfg):
    return MemoryGeoTransformerV1(runner.base.coarse_feat_refiner[0], **cfg['model']).cuda()


def baseline_group(observations):
    return {k: v.numpy() for k, v in observations['baseline'].items()}


@torch.no_grad()
def smoke(cfg, root):
    runner = SamfordRunner()
    data = source_rows(cfg, 'samford')
    selected = [next(r for r in data['train'] if r['history'] and r['category'] == 'strict_success'),
                next(r for r in data['validation'] if r['history'] and r['category'] == 'strict_success'),
                next(r for r in data['validation'] if r['history'] and r['category'] == 'precision_hard')]
    set_seed(cfg['seed'])
    model = create_model(runner, cfg).eval()
    base_sha = parameter_digest(runner.base)
    checks, first = [], None
    for row in selected:
        stored = prepare_observations(runner, row, cfg['budget'])
        first = stored if first is None else first
        observed = stored['observations']
        baseline_sha = tensor_fingerprint(observed['baseline'])
        disabled = fuse_correspondence_evidence(baseline_group(observed), [], **cfg['solver'])
        if not np.array_equal(disabled['estimated'], observed['baseline']['estimated'].numpy()):
            raise ValueError('Disabling history changed original output')
        history = observed['histories'][-1]
        for mode in ('memory', 'current-only'):
            inputs = model_inputs(observed, history, mode)
            result = model(**inputs)
            expected = model.frozen(inputs['source_points'][None], inputs['reference_points'][None],
                                    inputs['source_features'][None], inputs['reference_features'][None])
            if not torch.equal(result['source_coarse_raw'], expected[0][0]) or not torch.equal(result['reference_coarse_raw'], expected[1][0]):
                raise ValueError('Zero internal adapter is not exact original GeoTransformer')
            if not torch.equal(result['source_fine'], inputs['source_fine_features']) or not torch.equal(result['reference_fine'], inputs['reference_fine_features']):
                raise ValueError('Zero context head changed original fine features')
            group = predict_history(runner.base, model, observed, history, mode, cfg['budget']['coarse_pairs'])
            fused = fuse_correspondence_evidence(baseline_group(observed), [group], **cfg['solver'])
            original = next(c for c in fused['candidates'] if c['id'] == 'original-current') if fused['candidates'] else None
            if original and original['estimated'] != observed['baseline']['estimated'].tolist():
                raise ValueError('Original hypothesis was overwritten')
            if tensor_fingerprint(observed['baseline']) != baseline_sha:
                raise ValueError('Current correspondences changed in place')
            checks.append({'id': row['id'], 'mode': mode, 'original_current_evidence_unchanged': True,
                'zero_adapter_matches_original_history_pair_features': True, 'original_hypothesis_retained': True})
    # Real fine OT gradient only: no coarse surrogate and no final-pose loss.
    probe = create_model(runner, cfg)
    optimizer = torch.optim.SGD([p for p in probe.parameters() if p.requires_grad], lr=.01)
    gradients = []
    with torch.enable_grad():
        for step in range(3):
            optimizer.zero_grad()
            value = loss_for(runner.base, probe, first, 0, 'memory')['fine']
            value.backward()
            norms = {n: float(p.grad.norm()) for n, p in probe.named_parameters() if p.grad is not None}
            required = ['fine_context.weight'] if step == 0 else ['temporal.output.weight'] if step == 1 else [
                'temporal.query.weight', 'temporal.key.weight', 'temporal.value.weight', 'temporal.age.weight', 'temporal.log_scale']
            if any(not np.isfinite(norms.get(n, 0)) or norms.get(n, 0) <= 0 for n in required):
                raise ValueError('Fine OT gradient does not reach internal GeoTransformer memory: '+str(norms))
            gradients.append({'step': step, 'fine_ot_nll': float(value), 'norms': norms})
            optimizer.step()
    if parameter_digest(runner.base) != base_sha or any(p.grad is not None for p in runner.base.parameters()):
        raise ValueError('Original current model changed or acquired gradients')
    result = {'status': 'passed', 'checks': checks, 'fine_only_gradients': gradients,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'copied_frozen_parameters': sum(p.numel() for p in model.frozen.parameters()),
        'current_template_parameter_storage_shared': next(model.frozen.parameters()).data_ptr() == next(runner.base.coarse_feat_refiner[0].parameters()).data_ptr(),
        'probe_weights_used_for_training': False, 'script_sha256': sha256_file(__file__)}
    save_json(root/'preflight.json', result)
    print(result, flush=True)


def prepare(cfg, root, scene):
    plan_sha = freeze(cfg, root)
    runner = runner_for(scene)
    result, started = {}, time.perf_counter()
    for split, rows in source_rows(cfg, scene).items():
        records = []
        for i, source in enumerate(rows):
            row = {**source, 'split': split}
            path = path_for(root, scene, row)
            record_path = root/scene/'records'/split/(Path(row['id']).stem+'.json')
            if record_path.exists():
                record = read(record_path)
                if record['plan_sha256'] != plan_sha or record['sample_sha256'] != sha256_file(path):
                    raise ValueError('Prepared paired input changed')
            else:
                stored = prepare_observations(runner, row, cfg['budget'])
                stored['plan_sha256'] = plan_sha
                save_tensor(path, stored)
                observed = stored['observations']
                estimated = observed['baseline']['estimated'].numpy()
                metric = pose_errors(estimated, np.asarray(row['truth_for_evaluation_only']))
                if not np.array_equal(estimated, np.array(row['baseline']['estimated'])):
                    raise ValueError('Current branch differs from frozen original result')
                record = {'id': row['id'], 'reference': row['reference'], 'split': split, 'scene': scene,
                    'history': row['history'], 'truth_for_evaluation_only': row['truth_for_evaluation_only'],
                    'baseline': {'estimated': estimated.tolist(), **metric}, 'sample_sha256': sha256_file(path),
                    'plan_sha256': plan_sha, 'relative_sha256': row['relative_sha256'],
                    'original_current_branch_sha256': observed['original_current_branch_sha256'],
                    'baseline_evidence_sha256': observed['baseline_evidence_sha256'],
                    'cloud_sha256': {str(runner.cache.path(str(runner.dataset), n)):
                        sha256_file(runner.cache.path(str(runner.dataset), n)) for n in [row['id'], row['reference'], *row['history']]},
                    'gt_in_model_inputs': False,
                    'support': [{m: {'fine_positives': int(label[m]['fine'][:, :-1, :-1].sum()),
                                     'coarse_positives': int(label[m]['coarse']['positive'].sum())}
                                 for m in ('memory', 'current-only')} for label in stored['labels']]}
                save_json(record_path, record)
            records.append(record)
            if (i+1) % 24 == 0 or i+1 == len(rows):
                print({'stage': 'prepare', 'scene': scene, 'split': split, 'done': i+1, 'total': len(rows),
                       'seconds': round(time.perf_counter()-started)}, flush=True)
        result[split] = records
    save_json(root/scene/'data.json', {'status': 'passed', 'rows': result, 'plan_sha256': plan_sha,
        'loss_denominators': {s: sum(bool(r['history']) for r in rows) for s, rows in result.items()},
        'fine_positive_radius_m': runner.params.fine_loss.positive_radius})


class Store:
    def __init__(self, root, scene):
        self.root, self.scene, self.cache = root, scene, OrderedDict()

    def get(self, row):
        key = row['id']
        if key not in self.cache:
            path = path_for(self.root, self.scene, row)
            if sha256_file(path) != row['sample_sha256']:
                raise ValueError('Paired sample hash changed')
            self.cache[key] = torch.load(path, map_location='cpu', weights_only=True)
            if len(self.cache) > 24:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        return self.cache[key]


def train(cfg, root):
    plan_sha = check_plan(root)
    runner = SamfordRunner()
    data = read(root/'samford/data.json')['rows']
    available = {s: [r for r in rows if r['history']] for s, rows in data.items()}
    store = Store(root, 'samford')
    base_sha = parameter_digest(runner.base)
    rng = np.random.default_rng(cfg['seed'])
    draws = []
    while len(draws) < cfg['updates']*cfg['accumulate']:
        for j in rng.permutation(len(available['train'])):
            row = available['train'][j]
            draws.append({'id': row['id'], 'slot': int(rng.integers(len(row['history'])))})
    draws = draws[:cfg['updates']*cfg['accumulate']]
    order_sha = hashlib.sha256(json.dumps(draws).encode()).hexdigest()
    save_json(root/'training-order.json', {'draws': draws, 'sha256': order_sha,
        'distinct_queries': len({d['id'] for d in draws}), 'training_queries_with_history': len(available['train'])})
    lookup = {r['id']: r for r in available['train']}
    summaries, initial_sha = [], None
    for mode in ('memory', 'current-only'):
        folder = root/mode
        if (folder/'summary.json').exists():
            summaries.append(read(folder/'summary.json'))
            continue
        set_seed(cfg['seed'])
        model = create_model(runner, cfg)
        initial = parameter_digest(model)
        initial_sha = initial if initial_sha is None else initial_sha
        if initial != initial_sha:
            raise ValueError('Paired arms initialized differently')
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
            lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        history, best, best_step, start, grads = [], float('inf'), 0, 0, {}
        if (folder/'resume.pt').exists():
            saved = torch.load(folder/'resume.pt', map_location='cuda', weights_only=True)
            if saved['plan_sha256'] != plan_sha or saved['order_sha256'] != order_sha:
                raise ValueError('Resume provenance differs')
            model.load_state_dict(saved['model'], strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            history, best, best_step, start, grads = saved['history'], saved['best_loss'], saved['best_step'], saved['step'], saved['gradients']

        @torch.no_grad()
        def validation():
            model.eval()
            values = []
            for row in available['validation']:
                stored = store.get(row)
                slots = [loss_for(runner.base, model, stored, slot, mode, cfg['coarse_loss_weight'])
                         for slot in range(len(row['history']))]
                values.append({k: float(np.mean([float(v[k]) for v in slots])) for k in slots[0]})
            result = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
            if not np.isfinite(list(result.values())).all():
                raise ValueError('Nonfinite fixed-proposal validation objective')
            return result

        def checkpoint(step):
            return {'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'step': step, 'mode': mode, 'plan_sha256': plan_sha, 'order_sha256': order_sha,
                'initial_parameter_sha256': initial}

        def record(step, train_loss=None):
            nonlocal best, best_step
            value = validation()
            entry = {'step': step, 'validation': value, 'recent_training_loss': train_loss}
            if value['loss'] < best:
                best, best_step = value['loss'], step
                save_tensor(folder/'best.pt', {**checkpoint(step), 'metrics': entry})
            history.append(entry)
            save_tensor(folder/'last.pt', {**checkpoint(step), 'metrics': entry})
            save_tensor(folder/'resume.pt', {**checkpoint(step), 'optimizer': optimizer.state_dict(), 'history': history,
                'best_loss': best, 'best_step': best_step, 'gradients': grads})
            save_json(folder/'history.json', history)
            print({'stage': 'train', 'mode': mode, **entry, 'best_step': best_step}, flush=True)

        started, recent = time.perf_counter(), []
        if start == 0:
            record(0)
        for step in range(start+1, cfg['updates']+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for draw in draws[(step-1)*cfg['accumulate']:step*cfg['accumulate']]:
                value = loss_for(runner.base, model, store.get(lookup[draw['id']]), draw['slot'], mode, cfg['coarse_loss_weight'])['loss']
                if not torch.isfinite(value):
                    raise ValueError('Nonfinite geometry/fine objective')
                recent.append(float(value.detach()))
                (value/cfg['accumulate']).backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['gradient_clip_norm'])
            if not torch.isfinite(norm):
                raise ValueError('Nonfinite internal memory gradient')
            for name, p in model.named_parameters():
                if p.grad is not None and p.grad.norm() > 0 and name not in grads:
                    grads[name] = {'first_step': step, 'norm': float(p.grad.norm())}
            optimizer.step()
            if step % cfg['evaluate_every'] == 0 or step == cfg['updates']:
                record(step, float(np.mean(recent)))
                recent = []
        if parameter_digest(runner.base) != base_sha or any(p.grad is not None for p in runner.base.parameters()):
            raise ValueError('Original current model changed')
        required = ['fine_context.weight', 'temporal.output.weight', 'temporal.query.weight',
                    'temporal.key.weight', 'temporal.value.weight', 'temporal.log_scale', 'temporal.age.weight']
        if any(name not in grads for name in required):
            raise ValueError('Not all internal memory parameters trained')
        summary = {'status': 'trained', 'mode': mode, 'plan_sha256': plan_sha, 'best_step': best_step,
            'best_validation_loss': best, 'history': history, 'gradients': grads, 'seconds': time.perf_counter()-started,
            'initial_parameter_sha256': initial, 'order_sha256': order_sha, 'original_current_model_unchanged': True,
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}
        save_json(folder/'summary.json', summary)
        summaries.append(summary)
        del model, optimizer
        torch.cuda.empty_cache()
    if len({s['initial_parameter_sha256'] for s in summaries}) != 1 or len({s['order_sha256'] for s in summaries}) != 1:
        raise ValueError('Training comparison is not paired')
    save_json(root/'training.json', {'status': 'trained', 'arms': summaries, 'plan_sha256': plan_sha,
        'qcat_used_for_training_or_selection': False, 'loss_denominators': {s: len(rows) for s, rows in available.items()}})


def summarize(rows):
    result = {}
    baseline = [r['predictions'][0] for r in rows]
    for method in [p['method'] for p in rows[0]['predictions']]:
        ps = [next(p for p in r['predictions'] if p['method'] == method) for r in rows]
        result[method] = {**aggregate(ps), 'strict_1m_2deg': sum(p['rte'] < 1 and p['rre'] < 2 for p in ps),
            'paired_vs_baseline': paired_outcomes(baseline, ps),
            'new_errors_over10m': [p['id'] for b, p in zip(baseline, ps) if b['success'] and p['rte'] > 10]}
    return result


@torch.no_grad()
def evaluate(cfg, root, scene):
    plan_sha = check_plan(root)
    if read(root/'training.json')['plan_sha256'] != plan_sha:
        raise ValueError('Training and inference protocols differ')
    if (root/scene/'partial-evaluation.json').exists():
        print({'status': 'already-stopped', 'scene': scene, 'action': 'No automatic continuation after serious failure'}, flush=True)
        return
    runner, store = runner_for(scene), Store(root, scene)
    base_sha = parameter_digest(runner.base)
    records = read(root/scene/'data.json')['rows']['validation']
    models, checkpoint_sha = {}, {}
    set_seed(cfg['seed'])
    models['untrained'] = create_model(runner, cfg).eval()
    for mode in ('memory', 'current-only'):
        path = root/mode/'best.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['plan_sha256'] != plan_sha:
            raise ValueError('Wrong independent-branch checkpoint')
        models[mode] = create_model(runner, cfg).eval()
        models[mode].load_state_dict(saved['model'], strict=True)
        checkpoint_sha[mode] = sha256_file(path)
    ep = {'plan_sha256': plan_sha, 'data_sha256': sha256_file(root/scene/'data.json'), 'checkpoints': checkpoint_sha,
          'queries': [r['id'] for r in records], 'original_current_parameter_sha256': base_sha,
          'stopping_rule_predeclared': 'First completed query where trained-memory changes an original success to RTE>10m'}
    if (root/scene/'evaluation-plan.json').exists() and read(root/scene/'evaluation-plan.json') != ep:
        raise ValueError('Inference protocol changed')
    save_json(root/scene/'evaluation-plan.json', ep)
    eval_sha = sha256_file(root/scene/'evaluation-plan.json')
    rows, stopped = [], False
    for i, record in enumerate(records):
        path = root/scene/'registration'/(Path(record['id']).stem+'.json')
        if path.exists():
            row = read(path)
            if row['evaluation_plan_sha256'] != eval_sha:
                raise ValueError('Stored inference identity changed')
        else:
            stored = store.get(record)
            observed = stored['observations']
            baseline_sha = tensor_fingerprint(observed['baseline'])
            current = baseline_group(observed)
            truth = np.array(record['truth_for_evaluation_only'])
            ps = [{'id': record['id'], 'method': 'baseline', 'estimated': current['estimated'].tolist(),
                   **pose_errors(current['estimated'], truth)}]
            for method, key, mode in [('untrained-history', 'untrained', 'memory'), ('trained-memory', 'memory', 'memory'),
                ('trained-current-only', 'current-only', 'current-only'), ('trained-memory-repeat-current', 'memory', 'current-only'),
                ('trained-memory-no-temporal', 'memory', 'memory')]:
                groups = [predict_history(runner.base, models[key], observed, h, mode, cfg['budget']['coarse_pairs'],
                          enable_temporal=method != 'trained-memory-no-temporal')
                          for h in observed['histories']]
                fused = fuse_correspondence_evidence(current, groups, **cfg['solver'])
                estimated = fused['estimated']
                original = next((p for p in fused['candidates'] if p['id'] == 'original-current'), None)
                if original and original['estimated'] != observed['baseline']['estimated'].tolist():
                    raise ValueError('Original current hypothesis was overwritten')
                if tensor_fingerprint(observed['baseline']) != baseline_sha:
                    raise ValueError('Original current correspondence evidence was overwritten')
                history_metrics = [{'id': g['id'], 'estimated': g['estimated'].tolist(),
                    **pose_errors(g['estimated'], truth), 'fine_correspondences': len(g['scores']),
                    'diagnostics': g['diagnostics']} for g in groups]
                ps.append({'id': record['id'], 'method': method, 'estimated': estimated.tolist(), **pose_errors(estimated, truth),
                    'selected': fused['selected'], 'hypotheses': fused['candidates'], 'history_predictions': history_metrics,
                    'original_current_evidence_unchanged': True})
            row = {'id': record['id'], 'reference': record['reference'], 'predictions': ps,
                'truth_for_evaluation_only': truth.tolist(), 'evaluation_plan_sha256': eval_sha,
                'original_current_branch_sha256': record['original_current_branch_sha256'],
                'baseline_evidence_sha256': baseline_sha, 'gt_in_model_inputs': False}
            save_json(path, row)
        rows.append(row)
        learned = next(p for p in row['predictions'] if p['method'] == 'trained-memory')
        if row['predictions'][0]['success'] and learned['rte'] > 10:
            stopped = True
            print({'stage': 'evaluate', 'status': 'stopped-serious-failure', 'scene': scene, 'done': i+1,
                   'id': row['id'], 'rte': learned['rte'], 'rre': learned['rre']}, flush=True)
            break
        if (i+1) % 24 == 0 or i+1 == len(records):
            print({'stage': 'evaluate', 'scene': scene, 'done': i+1, 'total': len(records),
                'success': {m: sum(next(p for p in r['predictions'] if p['method'] == m)['success'] for r in rows)
                            for m in cfg['controls']}}, flush=True)
    if parameter_digest(runner.base) != base_sha:
        raise ValueError('Original model weights changed in inference')
    groups = {'all-natural' if not stopped else 'stopped-chronological-prefix': summarize(rows)}
    certified_count = None
    if scene == 'qcat':
        audit = read(Path(cfg['qcat_source'])/'recovery-audit.json')
        certified = {r['id'] for r in audit['rows'] if r['history_certificate']}
        subset = [r for r in rows if r['id'] in certified]
        certified_count = len(subset)
        if subset:
            groups['completed-history-certified'] = summarize(subset)
    result = {'status': 'stopped-serious-failure' if stopped else 'passed', 'rows': rows, 'groups': groups,
        'complete_scene_evaluation': not stopped, 'completed_queries': len(rows), 'planned_queries': len(records),
        'completed_history_certified': certified_count, 'planned_history_certified': 31 if scene == 'qcat' else None,
        'evaluation_plan_sha256': eval_sha, 'original_current_model_unchanged': True,
        'scope': 'Development validation. A stopped chronological prefix is not a full-scene or random-sample result.'}
    save_json(root/scene/('partial-evaluation.json' if stopped else 'evaluation.json'), result)
    save_json(root/scene/'evaluation-status.json', {k: v for k, v in result.items() if k not in ('rows', 'groups')})
    print({g: {m: (s['success_count'], s['strict_1m_2deg']) for m, s in values.items()} for g, values in groups.items()}, flush=True)


def verify(cfg, root):
    plan_sha = check_plan(root)
    counts = {'samples': 0, 'history_mode_packs': 0, 'fixed_fine_targets': 0, 'pose_errors': 0,
              'boundary_label_disagreements': 0, 'original_current_evidence_hashes': 0}
    relative, clouds, scopes = {}, {}, {}
    for scene in ('samford', 'qcat'):
        if not (root/scene/'data.json').exists():
            continue
        data = read(root/scene/'data.json')
        store = Store(root, scene)
        for split, rows in data['rows'].items():
            for row in rows:
                stored = store.get(row)
                observed = stored['observations']
                if tensor_fingerprint(observed['baseline']) != row['baseline_evidence_sha256']:
                    raise ValueError('Original current evidence hash differs')
                counts['original_current_evidence_hashes'] += 1
                counts['samples'] += 1
                relative.update(row['relative_sha256']); clouds.update(row['cloud_sha256'])
                truth = np.array(row['truth_for_evaluation_only'])
                for slot, history in enumerate(observed['histories']):
                    for mode in ('memory', 'current-only'):
                        if set(model_inputs(observed, history, mode, device='cpu')) != set(INPUT_KEYS):
                            raise ValueError('Truth leaked into network input keys')
                        transform = history[mode]['estimated_source_to_current'].numpy()
                        labels = stored['labels'][slot][mode]
                        if not np.allclose(labels['label_source_to_reference'].numpy(), truth@transform, atol=1e-4, rtol=1e-6):
                            raise ValueError('Label transform composition is wrong')
                        source, reference = history[mode]['source'], observed['reference']
                        pairs = history[mode]['fixed_loss_pairs']
                        q, r = source['knn_points'][pairs['source']].numpy().astype(float), reference['knn_points'][pairs['reference']].numpy().astype(float)
                        qm, rm = source['knn_masks'][pairs['source']].numpy(), reference['knn_masks'][pairs['reference']].numpy()
                        label_t = labels['label_source_to_reference'].numpy().astype(float)
                        distances = np.linalg.norm((q@label_t[:3, :3].T+label_t[:3, 3])[:, :, None]-r[:, None], axis=-1)
                        valid = qm[:, :, None]&rm[:, None, :]
                        expected = (distances < data['fine_positive_radius_m'])&valid
                        actual = labels['fine'].numpy()
                        differing = expected != actual[:, :-1, :-1]
                        boundary = np.abs(distances-data['fine_positive_radius_m']) <= 1e-4
                        if (differing&~boundary).any():
                            raise ValueError('Fine geometry labels disagree outside numeric boundary')
                        counts['boundary_label_disagreements'] += int(differing.sum())
                        positive = actual[:, :-1, :-1]
                        if not np.array_equal(qm&~positive.any(-1), actual[:, :-1, -1]) or not np.array_equal(rm&~positive.any(-2), actual[:, -1, :-1]):
                            raise ValueError('Fine dustbin labels disagree')
                        counts['fixed_fine_targets'] += 1
                        counts['history_mode_packs'] += 1
        path = root/scene/'partial-evaluation.json'
        path = path if path.exists() else root/scene/'evaluation.json'
        if path.exists():
            evaluation = read(path)
            scopes[scene] = {k: evaluation[k] for k in ('status', 'complete_scene_evaluation', 'completed_queries', 'planned_queries')}
            for row in evaluation['rows']:
                truth = np.asarray(row['truth_for_evaluation_only'])
                for p in row['predictions']:
                    t = np.asarray(p['estimated'])
                    rte = float(np.linalg.norm(t[:3, 3]-truth[:3, 3]))
                    rre = float(np.degrees(np.arccos(np.clip((np.trace(t[:3, :3]@truth[:3, :3].T)-1)/2, -1, 1))))
                    if abs(rte-p['rte']) > 1e-9 or abs(rre-p['rre']) > 1e-8 or bool(rte < 2 and rre < 5) != p['success']:
                        raise ValueError('Independently recomputed pose error differs')
                    if p['method'] != 'baseline':
                        original = next((c for c in p['hypotheses'] if c['id'] == 'original-current'), None)
                        if original and original['estimated'] != row['predictions'][0]['estimated']:
                            raise ValueError('Original pose hypothesis was not retained')
                    counts['pose_errors'] += 1
    for name, digest in {**relative, **clouds}.items():
        if sha256_file(name) != digest:
            raise ValueError('Source cloud or relative transform changed')
    result = {'status': 'passed', 'plan_sha256': plan_sha, 'counts': counts, 'scenes': scopes,
        'encoded_source_clouds': len(clouds), 'predicted_relative_transform_files': len(relative),
        'original_sources_models_and_previous_results_unchanged': True, 'qcat_used_for_training_or_selection': False}
    save_json(root/'verification.json', result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'prepare', 'train', 'evaluate', 'verify'])
    parser.add_argument('--scene', choices=['samford', 'qcat'], default='samford')
    args = parser.parse_args()
    cfg = read(CONFIG); root = Path(cfg['output']); root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'smoke': smoke(cfg, root)
    elif args.stage == 'prepare': prepare(cfg, root, args.scene)
    elif args.stage == 'train': train(cfg, root)
    elif args.stage == 'evaluate': evaluate(cfg, root, args.scene)
    else: verify(cfg, root)


if __name__ == '__main__':
    main()
