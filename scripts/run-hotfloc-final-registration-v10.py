#!/usr/bin/env python3
"""Final frozen-head transfer evaluation, resumeable, with a cohort severe stop."""
import argparse
import gc
import importlib.util
from pathlib import Path
import time

import numpy as np
import torch

from comem.evaluation.candidates import save_json
from comem.evaluation.temporal_alignment import pose_errors
from comem.experiments.samford import REPO, read
from comem.experiments import final_registration_v10 as f
from comem.models.current_competition_precenter_v3 import graph
from comem.training.coarse import parameter_digest, sha256_file

CONFIG = REPO/'config/hotfloc/final-registration-v10.json'
SOURCES = ['config/hotfloc/final-registration-v10.json', 'comem/experiments/final_registration_v10.py',
    'scripts/run-hotfloc-final-registration-v10.py', 'comem/experiments/frame_evidence_v5.py',
    'comem/experiments/temporal_geometry_v1.py', 'comem/models/current_competition_precenter_v3.py',
    'comem/models/memory_geotransformer_v1.py', 'comem/experiments/geotransformer_memory.py',
    'comem/runtime/hypothesis_preserving_fusion.py', 'comem/runtime/final_pose_retention.py',
    'comem/runtime/joint_correspondence_evidence.py', 'scripts/run-hotfloc-backend-full-v1.py',
    'scripts/run-hotfloc-wild-backend-v1.py', 'scripts/audit-hotfloc-memory-patch-entry-v9.py']


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO/path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def freeze():
    cfg = read(CONFIG); root = Path(cfg['output']); root.mkdir(exist_ok=True)
    if (root/'plan.json').exists():
        check(root); return cfg, root, read(root/'plan.json')
    archive = Path(cfg['archive']); scenes = list(cfg['scene_order'])
    if cfg['append_all_archived_wild_record_pairs']:
        scenes += sorted(p.parent.name for p in archive.glob('wild-*/manifest.json'))
    protected = {str(CONFIG): sha256_file(CONFIG)}
    for p in [REPO/'config/hotfloc/active-backend.json', REPO/cfg['head_config'],
        Path('/output/hotfloc/absolute-expanded-v7/plan.json'), Path('/output/hotfloc/absolute-expanded-v7/selection.json'),
        Path('/output/hotfloc/geometry-objective-multiseed-v9/protocol.json'),
        Path('/output/hotfloc/geotransformer-memory-v1/memory/best.pt'),
        *[Path(v) for v in cfg['head_checkpoints'].values()]]:
        protected[str(p)] = sha256_file(p)
    selection = read('/output/hotfloc/absolute-expanded-v7/selection.json')['rows']['train']
    training = {n for row in selection for n in [row['row']['id'], *row['row']['history']]}
    metadata = []
    for scene in scenes:
        p = archive/scene/'manifest.json'; m = read(p)
        assert len({r['id'] for r in m['queries']}) == len(m['queries'])
        rows = []
        for row in m['queries']:
            source = archive/scene/'registration'/(Path(row['id']).stem+'.json')
            a = read(source); assert a['id'] == row['id'] and a['history'] == row['history']
            protected[str(source)] = sha256_file(source)
            rows.append(dict(id=row['id'], archive_file=str(source), archive_sha256=protected[str(source)],
                expanded_training_observation_overlap=bool(set([row['id'], *row['history']]) & training)))
        protected[str(p)] = sha256_file(p)
        save_json(root/scene/'manifest.json', dict(scene=scene, rows=rows, source_manifest=str(p), source_sha256=protected[str(p)],
            scope=m['scope'], queries=len(rows), training_overlap=sum(r['expanded_training_observation_overlap'] for r in rows)))
        metadata.append(dict(scene=scene, queries=len(rows), training_overlap=sum(r['expanded_training_observation_overlap'] for r in rows),
            manifest_sha256=sha256_file(root/scene/'manifest.json')))
    heads = {}
    for seed, path in cfg['head_checkpoints'].items():
        cp = torch.load(path, map_location='cpu', weights_only=True)
        heads[seed] = dict(path=path, step=cp['step'], sha256=sha256_file(path))
    plan = dict(config=cfg, scenes=metadata, heads=heads, source_sha256={n: sha256_file(REPO/n) for n in SOURCES},
        protected_sha256=protected, primary_initialization_fixed_before_transfer=42,
        no_test_selection=True, no_training=True, no_git_commit_or_push=True,
        development='V9 QCAT753/Samford208 were used for checkpoint selection; transfer sets are never used for reselection. Prior scene inspection is disclosed; no blind-test claim.',
        metric_policy='Save raw and archived upstream GT metrics; original radius-eligible population and all input queries separately, both RTE/RRE means+medians on same populations. Wild macro averages use twelve ordered pairs per forest, never merged galleries.',
        compute_policy='Same current/V1 hypotheses,64 history coarse pairs and5 joint refinements; extra head and complete V1 retention add compute. Reuse original retrieval caches; do not claim equal total runtime.')
    save_json(root/'plan.json', plan)
    print(dict(stage='frozen', scenes=len(metadata), queries=sum(s['queries'] for s in metadata), heads=heads), flush=True)
    return cfg, root, plan


def check(root):
    plan = read(root/'plan.json')
    for p, h in plan['source_sha256'].items():
        assert sha256_file(REPO/p) == h, p
    # Per-query files are checked when consumed; avoid rehashing tens of thousands at every resume.
    for p, h in plan['protected_sha256'].items():
        if '/registration/' not in p:
            assert sha256_file(p) == h, p
    for s in plan['scenes']:
        assert sha256_file(root/s['scene']/'manifest.json') == s['manifest_sha256']
    return True


def setup_runner(scene, cfg, root):
    old = module('final_v10_original_runner', 'scripts/run-hotfloc-backend-full-v1.py')
    out = Path(cfg['archive'])/scene; data = read(out/'manifest.json')
    if scene.startswith('wild-'):
        wild = module('final_v10_wild_runner', 'scripts/run-hotfloc-wild-backend-v1.py')
        runner = wild.WildRunner(scene, data, out)
    else:
        runner = old.Runner(scene, data, out)
    original_cfg = read(REPO/'config/hotfloc/geotransformer-full-benchmark-v1.json')
    v1 = old.load_adapter(runner, original_cfg, '/output/hotfloc/geotransformer-memory-v1/memory/best.pt')
    untrained = old.load_adapter(runner, original_cfg)
    hc = read(REPO/cfg['head_config'])
    models = {}
    for seed, path in cfg['head_checkpoints'].items():
        models[seed] = graph({**hc, 'seed': int(seed)}).eval()
        models[seed].load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'], strict=True)
    zero = graph(hc).eval()
    solver = dict(acceptance_radius=float(runner.base.fine_matching.acceptance_radius), history_mass=1., refinements=5)
    relation = read(REPO/'config/hotfloc/temporal-correspondence-geometry-v1.json')
    return runner, v1, untrained, models, zero, hc, solver, relation, original_cfg['budget']


@torch.no_grad()
def evaluate_scene(scene, cfg, root, plan):
    assert not (root/'STOPPED.json').exists(), 'Cohort stopped: attribution/reporting only'
    manifest = read(root/scene/'manifest.json'); out = root/scene; plan_sha = sha256_file(root/'plan.json')
    if (out/'complete.json').exists():
        return True
    runner, v1, untrained, models, zero, hc, solver, relation, budget = setup_runner(scene, cfg, root)
    base_digest, v1_digest = parameter_digest(runner.base), parameter_digest(v1)
    done = len(list((out/'registration').glob('*.json'))); started = time.monotonic()
    for i, row in enumerate(manifest['rows']):
        path = out/'registration'/(Path(row['id']).stem+'.json')
        if path.exists():
            assert read(path)['plan_sha256'] == plan_sha
            continue
        tick = time.perf_counter(); source = Path(row['archive_file'])
        assert sha256_file(source) == row['archive_sha256']
        a = read(source)
        current, output = f.capture_current(runner, a['id'], a['reference'])
        assert np.max(np.abs(current['original']['estimated'].numpy()-np.asarray(a['predictions']['baseline']['estimated']))) < 1e-5, (scene, row['id'], 'baseline replay')
        relative = {}
        for name in a['history']:
            p = Path(cfg['archive'])/scene/'relative'/(Path(name).stem+'--'+Path(a['id']).stem+'.json')
            rel = read(p); assert rel['history'] == name and rel['current'] == a['id']
            relative[name] = rel['estimated']
        observed = f.observed_views(runner, a['id'], a['reference'], a['history'], relative, current['original'], output, budget)
        obs, proposals, replay = f.pack_observations(runner.base, v1, untrained, observed, current, relation, hc, budget['coarse_pairs'], solver)
        delta = float(np.max(np.abs(replay['estimated']-np.asarray(a['predictions']['memory-42']['estimated']))))
        assert delta < 1e-7, (scene, a['id'], 'V1 replay', delta)
        replay_seconds = time.perf_counter()-tick
        if i == 0:
            z = f.infer(runner.base, zero, obs, proposals, hc, solver)
            assert np.array_equal(z['estimated'], replay['estimated']), 'Actual zero-head identity failed'
        results = {}
        for seed, model in models.items():
            torch.cuda.synchronize(); start = time.perf_counter()
            p = f.infer(runner.base, model, obs, proposals, hc, solver)
            torch.cuda.synchronize()
            results['absolute-'+seed] = dict(estimated=p['estimated'].tolist(), selected=p['selected'], hypotheses=p['candidates'],
                incremental_head_and_resolve_seconds=time.perf_counter()-start)
        # All inference complete before evaluation labels are accessed.
        predictions = {k: a['predictions'][k] for k in ('baseline', 'untrained-history', 'memory-42')}
        for p in results.values():
            p['raw'] = pose_errors(p['estimated'], a['truth_for_evaluation_only'])
            p['upstream_gt'] = pose_errors(p['estimated'], a['upstream_truth_for_evaluation_only'])
        predictions.update(results)
        severe = [dict(method=k, truth=t, metrics=p[t]) for k, p in results.items() for t in ('raw', 'upstream_gt')
            if (predictions['baseline'][t]['success'] or predictions['memory-42'][t]['success']) and p[t]['rte'] > 10]
        saved = {**{k: a[k] for k in ('id', 'reference', 'history', 'top20', 'msgv_scores', 'original_msgv_order',
            'truth_for_evaluation_only', 'upstream_truth_for_evaluation_only', 'original_radius_query_eligible', 'nearest_reference_xy_m',
            'original_common_retrieval_success')}, 'predictions': predictions, 'plan_sha256': plan_sha,
            'archive_file': str(source), 'archive_sha256': row['archive_sha256'], 'v1_replay_max_abs': delta,
            'expanded_training_observation_overlap': row['expanded_training_observation_overlap'],
            'relative_estimates': relative, 'replay_and_pack_seconds': replay_seconds, 'seconds': time.perf_counter()-tick,
            'base_provenance': runner.provenance, 'severe': severe}
        save_json(path, saved); done += 1
        print(dict(stage='final-registration', scene=scene, done=done, total=len(manifest['rows']),
            seconds=round(saved['seconds'], 2), v1=predictions['memory-42']['upstream_gt'],
            heads={k: v['upstream_gt'] for k, v in results.items()}, severe=severe), flush=True)
        save_json(out/'progress.json', dict(done=done, total=len(manifest['rows']), elapsed_seconds=time.monotonic()-started, last_id=a['id']))
        if severe:
            save_json(root/'STOPPED.json', dict(scene=scene, id=a['id'], row_file=str(path), severe=severe, rule=cfg['stop']))
            return False
    assert parameter_digest(runner.base) == base_digest and parameter_digest(v1) == v1_digest
    save_json(out/'complete.json', dict(queries=done, base_unchanged=True, v1_unchanged=True, plan_sha256=plan_sha))
    return True


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['freeze', 'evaluate', 'check'])
    parser.add_argument('--scene'); args = parser.parse_args()
    cfg, root, plan = freeze()
    if args.stage == 'check':
        print(dict(protected_checks=check(root)), flush=True)
    elif args.stage == 'evaluate':
        scenes = [args.scene] if args.scene else [v['scene'] for v in plan['scenes']]
        assert set(scenes) <= {v['scene'] for v in plan['scenes']}
        for scene in scenes:
            if not evaluate_scene(scene, cfg, root, plan):
                return
            gc.collect(); torch.cuda.empty_cache()
        if all((root/s['scene']/'complete.json').exists() for s in plan['scenes']):
            save_json(root/'complete.json', dict(scenes=len(plan['scenes']), no_training=True, protected_checks=check(root)))


if __name__ == '__main__':
    main()
