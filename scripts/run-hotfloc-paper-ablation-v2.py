#!/usr/bin/env python3
"""Expanded fixed-reference ablations; archived full-method predictions remain sealed."""
import argparse
import importlib.util
from pathlib import Path
import time

import numpy as np
import torch

from comem.evaluation.candidates import save_json
from comem.evaluation.temporal_alignment import pose_errors
from comem.evaluation.temporal_correspondence_geometry import correspondence_indices
from comem.experiments import final_registration_v10 as fine, frame_evidence_v5 as head
from comem.experiments import paper_ablation_v2 as current
from comem.experiments.samford import REPO, read
from comem.experiments.temporal_geometry_v1 import nodes
from comem.models.current_competition_precenter_v3 import graph
from comem.training.coarse import sha256_file, parameter_digest


CONFIG = REPO / 'config/hotfloc/paper-ablation-v2.json'
BASE_METHODS = ('baseline', 'untrained-history', 'memory-42', 'absolute-42')
CORE_METHODS = ('baseline', 'trained-current-only', 'memory-42', 'absolute-42')
HISTORY_METHODS = ('frozen-head-current', 'repeat-3', 'absolute-42')
EXPECTED = {'qcat': (753, 670, 701), 'samford': (1309, 1231, 1242),
            'riverside': (465, 395, 414), 'dcc': (307, 268, 275)}


def module(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def metrics(pose, truth):
    value = pose_errors(pose, truth)
    value['strict'] = value['rte'] < 1 and value['rre'] < 2
    return value


def expected_predictions(scene, source, development):
    if scene != 'qcat':
        return {m: source['predictions'][m] for m in BASE_METHODS}
    row = development[source['id']]
    assert row['reference'] == source['reference']
    return {'baseline': row['baseline'], 'untrained-history': source['predictions']['untrained-history'],
            'memory-42': row['v1'], 'absolute-42': row['prediction']}


def freeze():
    cfg = read(CONFIG); root = Path(cfg['output']); root.mkdir(parents=True, exist_ok=True)
    if (root / 'evaluation-plan.json').exists():
        return cfg, root, read(root / 'evaluation-plan.json')
    original = read(REPO / cfg['frozen_evaluation_config'])
    archive, output = Path(original['archive']), Path('/output/hotfloc')
    dev_path = output / 'absolute-expanded-v7/joint-within/step-256.json'
    development = {r['id']: r for r in read(dev_path)['rows'] if r['id'].startswith('QCAT/')}
    overlap_path = output / 'final-registration-v10/physical-overlap-audit.json'
    overlap = read(overlap_path)['rows']
    policy_path = Path(cfg['control_failure_authorization'])
    assert read(policy_path)['user_direction'] == '保留对照失败并继续，今后完整方法新增严重错配时再停'
    protected = {str(p): sha256_file(p) for p in [CONFIG, dev_path, overlap_path, policy_path,
        Path(original['head_checkpoints']['42']), output / 'geotransformer-memory-v1/memory/best.pt',
        REPO / 'config/hotfloc/active-backend.json']}
    scenes = {}
    for scene in cfg['core_scenes']:
        manifest_path = archive / scene / 'manifest.json'; manifest = read(manifest_path)
        folder = archive / scene if scene == 'qcat' else (
            output / 'comem-fine-paper-samford-v1/samford' if scene == 'samford'
            else output / 'final-registration-v10' / scene)
        common_disjoint = {r['id'] for r in overlap.get(scene, []) if not r['physical_observation_overlap']}
        records = []; counts = {'baseline': 0, 'absolute-42': 0}
        for query in manifest['queries']:
            path = folder / 'registration' / (Path(query['id']).stem + '.json'); row = read(path)
            assert row['id'] == query['id'] and row['history'] == query['history']
            if not row['original_radius_query_eligible']: continue
            pred = expected_predictions(scene, row, development)
            for name in counts:
                counts[name] += metrics(pred[name]['estimated'], row['upstream_truth_for_evaluation_only'])['success']
            relative = []
            for name in row['history']:
                p = archive / scene / 'relative' / (Path(name).stem + '--' + Path(row['id']).stem + '.json')
                rr = read(p); assert rr['current'] == row['id'] and rr['history'] == name
                relative.append(dict(file=str(p), sha256=sha256_file(p)))
            records.append(dict(id=row['id'], source=str(path), source_sha256=sha256_file(path), relative=relative,
                history_control=scene in cfg['history_scenes'] and len(row['history']) == 3,
                training_observations_disjoint=(row['id'] in common_disjoint) if common_disjoint else scene != 'qcat',
                development_query=scene == 'qcat'))
        assert (len(records), counts['baseline'], counts['absolute-42']) == EXPECTED[scene], (scene, len(records), counts)
        scenes[scene] = dict(records=records, queries=len(records),
                             history_queries=sum(r['history_control'] for r in records),
                             manifest=str(manifest_path), manifest_sha256=sha256_file(manifest_path))
    sources = ['scripts/run-hotfloc-paper-ablation-v2.py', 'comem/experiments/paper_ablation_v2.py',
        'scripts/run-hotfloc-paper-history-controls.py', 'scripts/run-hotfloc-final-registration-v10.py',
        'comem/experiments/final_registration_v10.py', 'comem/experiments/frame_evidence_v5.py',
        'comem/models/current_competition_precenter_v3.py']
    plan = dict(config=cfg, scenes=scenes, protected_sha256=protected,
        source_sha256={p: sha256_file(REPO / p) for p in sources},
        qcat_development_source=str(dev_path), no_gt_in_inference=True,
        core='Original complete paper populations; recompute errors from archived baseline/A1/A2 poses and infer the newly trained current-only model.',
        history='All original eligible three-history observations, not an expanded subset selected by successes.',
        input_control='Frozen published A2 weights. Current replica slots match real coarse/fine point counts and ages, identity alignment, and independently generated pose hypotheses.',
        budget='Same reference and fine calibrator architecture. Removing history reduces input and compute; no equal-total-runtime claim.',
        checkpoint='New current-only checkpoint selected solely on original QCAT753/Samford208 development evaluation; frozen before transfer.',
        stop='Control failures are retained under the explicit approved history-control exception. Full real-history replay divergence or new severe full-method mismatch stops all subsequent evaluation.',
        no_git_commit_or_push=True, no_downloads=True)
    save_json(root / 'evaluation-plan.json', plan)
    print({s: dict(core=v['queries'], history=v['history_queries']) for s, v in scenes.items()}, flush=True)
    return cfg, root, plan


def check_plan(root, plan):
    for p, digest in plan['protected_sha256'].items(): assert sha256_file(p) == digest, p
    for p, digest in plan['source_sha256'].items(): assert sha256_file(REPO / p) == digest, p
    for entry in plan['scenes'].values(): assert sha256_file(entry['manifest']) == entry['manifest_sha256']
    return sha256_file(root / 'evaluation-plan.json')


@torch.no_grad()
def run_scene(scene, cfg, root, plan):
    assert not (root / 'STOPPED.json').exists()
    cohort = plan['scenes'][scene]; folder = root / 'evaluation' / scene
    if (folder / 'complete.json').exists(): return
    plan_sha = check_plan(root, plan)
    trainer = root / 'current-only'; assert read(trainer / 'training.json')['completed']
    selected_path = trainer / 'best.pt'; selected = torch.load(selected_path, map_location='cpu', weights_only=True)
    receipt = dict(checkpoint=str(selected_path), sha256=sha256_file(selected_path), selected_step=selected['step'],
                   fixed_last_checkpoint=str(trainer / 'step-256.pt'),
                   fixed_last_sha256=sha256_file(trainer / 'step-256.pt'),
                   training_history_sha256=sha256_file(trainer / 'history.json'), plan_sha256=plan_sha)
    path = root / 'selected-current-checkpoint.json'
    if path.exists(): assert read(path) == receipt
    else: save_json(path, receipt)
    driver = module('paper_v2_original_driver', 'scripts/run-hotfloc-final-registration-v10.py')
    controls = module('paper_v2_original_controls', 'scripts/run-hotfloc-paper-history-controls.py')
    original = read(REPO / cfg['frozen_evaluation_config'])
    runner, v1, untrained, models, zero, hc, solver, relation, budget = driver.setup_runner(
        scene, {**original, 'head_checkpoints': {'42': original['head_checkpoints']['42']}}, root)
    trained = graph(hc).eval(); trained.load_state_dict(selected['model'], strict=True)
    last = graph(hc).eval()
    last.load_state_dict(torch.load(trainer / 'step-256.pt', map_location='cpu', weights_only=True)['model'], strict=True)
    released = models['42']; digests = [parameter_digest(m) for m in (runner.base, v1, trained, released, last)]
    development = {r['id']: r for r in read(plan['qcat_development_source'])['rows'] if r['id'].startswith('QCAT/')}
    history_ids = [r['id'] for r in cohort['records'] if r['history_control']]
    replay_ids = {history_ids[int(i)] for i in np.linspace(0, len(history_ids)-1, min(8, len(history_ids)), dtype=int)} if history_ids else set()
    previous_root = Path('/output/hotfloc/comem-fine-paper-history-v1') / scene / 'rows'
    started = time.monotonic(); done = 0
    for index, entry in enumerate(cohort['records'], 1):
        target = folder / 'rows' / (Path(entry['id']).stem + '.json')
        if target.exists():
            existing = read(target); assert existing['plan_sha256'] == plan_sha and existing['current_checkpoint_sha256'] == receipt['sha256']
            done += 1; continue
        assert not (root / 'STOPPED.json').exists()
        source_path = Path(entry['source']); assert sha256_file(source_path) == entry['source_sha256']
        source = read(source_path); expected = expected_predictions(scene, source, development)
        tick = time.perf_counter()
        packed, output = fine.capture_current(runner, source['id'], source['reference'])
        replay_delta = float(np.max(np.abs(packed['original']['estimated'].numpy()-np.asarray(expected['baseline']['estimated']))))
        assert replay_delta < 1e-5, (scene, entry['id'], 'original-current replay', replay_delta)
        indices = correspondence_indices(*[packed['original'][k].numpy() for k in ('source', 'reference', 'scores')], 512)
        context_nodes = nodes(*[packed['original'][k][indices] for k in ('source', 'reference', 'scores')], 0)
        initial_log = runner.base.optimal_transport(packed['raw_logits'].cuda(),
             packed['patches']['query_masks'].cuda(), packed['patches']['reference_masks'].cuda())
        proposal = head.proposals(packed, initial_log, 0, hc['source_groups'], hc['candidates_per_source'], hc['seed'])
        value = current.current_only(packed, context_nodes, proposal)
        predictions = {m: dict(estimated=p['estimated'], reused_archived_prediction=True) for m, p in expected.items()}
        if selected['step'] == 0:
            if index == 1:
                z = current.infer(runner.base, trained, value, hc)
                assert np.array_equal(z['estimated'], packed['original']['estimated'].numpy())
            predictions['trained-current-only'] = dict(estimated=packed['original']['estimated'].tolist(),
                reused_exact_zero_identity=True, selected_development_step=0)
        else:
            predictions['trained-current-only'] = current.infer(runner.base, trained, value, hc)
        predictions['current-only-last256'] = current.infer(runner.base, last, value, hc)
        history_detail = None; full_replay = None
        if entry['history_control']:
            predictions['frozen-head-current'] = current.infer(runner.base, released, value, hc)
            relative = {}
            for rr in entry['relative']:
                assert sha256_file(rr['file']) == rr['sha256']; rel = read(rr['file'])
                relative[rel['history']] = rel['estimated']
            observed = fine.observed_views(runner, source['id'], source['reference'], source['history'],
                                          relative, packed['original'], output, budget)
            replica = controls.repeated_views(runner, observed)
            a = [{k: len(h['memory']['source'][k]) for k in ('coarse_points', 'fine_points')} for h in observed['histories']]
            b = [{k: len(h['memory']['source'][k]) for k in ('coarse_points', 'fine_points')} for h in replica['histories']]
            assert a == b
            repeated, repeated_v1 = controls.predict(runner, v1, untrained, released, replica, packed, relation, hc, budget, solver)
            predictions['repeat-3'] = dict(estimated=repeated['estimated'].tolist(), selected=repeated['selected'])
            history_detail = dict(real_slot_sizes=a, replica_slot_sizes=b, replica_alignment='identity',
                                  same_slot_ages=True, own_replica_v1_pose=repeated_v1['estimated'].tolist())
            old_path = previous_root / (Path(source['id']).stem + '.json')
            if old_path.exists():
                old = read(old_path); assert old['reference'] == source['reference']
                for now, before in [('repeat-3', 'repeat-3'), ('frozen-head-current', 'head-only')]:
                    delta = float(np.max(np.abs(np.asarray(predictions[now]['estimated'])-np.asarray(old['predictions'][before]['estimated']))))
                    assert delta < 1e-7, (scene, entry['id'], now, 'old32 replay', delta)
                history_detail['reproduced_previous_32_case'] = True
            if source['id'] in replay_ids:
                real, replay = controls.predict(runner, v1, untrained, released, observed, packed, relation, hc, budget, solver)
                delta = float(np.max(np.abs(real['estimated']-np.asarray(expected['absolute-42']['estimated']))))
                full_replay = dict(max_abs_pose_delta=delta, estimated=real['estimated'].tolist())
                if delta >= 1e-5:
                    save_json(root / 'STOPPED.json', dict(scene=scene, id=source['id'], reason='Complete-method archived-pose replay differs', detail=full_replay))
                    raise RuntimeError('Full-method replay changed; stopped for diagnosis')
        severe = []
        for truth_name, truth_key in [('raw', 'truth_for_evaluation_only'), ('upstream_gt', 'upstream_truth_for_evaluation_only')]:
            for pred in predictions.values(): pred[truth_name] = metrics(pred['estimated'], source[truth_key])
            for name in ('trained-current-only', 'current-only-last256', 'frozen-head-current', 'repeat-3'):
                if name in predictions and predictions[name][truth_name]['rte'] > 10 and any(predictions[m][truth_name]['success'] for m in ('baseline', 'memory-42', 'absolute-42')):
                    severe.append(dict(method=name, truth=truth_name, **predictions[name][truth_name]))
        saved = dict(scene=scene, id=source['id'], reference=source['reference'], history=source['history'],
                     predictions=predictions, control_severe=severe, history_detail=history_detail,
                     complete_method_replay=full_replay, original_current_replay_max_abs=replay_delta,
                     source_sha256=entry['source_sha256'], current_checkpoint_sha256=receipt['sha256'],
                     plan_sha256=plan_sha, development_query=entry['development_query'],
                     training_observations_disjoint=entry['training_observations_disjoint'],
                     truth_for_evaluation_only=source['truth_for_evaluation_only'],
                     upstream_truth_for_evaluation_only=source['upstream_truth_for_evaluation_only'],
                     seconds=time.perf_counter()-tick)
        save_json(target, saved); done += 1
        if index % 16 == 0 or index == len(cohort['records']):
            save_json(folder / 'progress.json', dict(done=done, total=len(cohort['records']), elapsed_seconds=time.monotonic()-started))
            print(dict(stage='expanded-ablation', scene=scene, done=done, total=len(cohort['records']), seconds=round(saved['seconds'], 3)), flush=True)
    assert [parameter_digest(m) for m in (runner.base, v1, trained, released, last)] == digests
    save_json(folder / 'complete.json', dict(queries=done, plan_sha256=plan_sha, current_checkpoint_sha256=receipt['sha256'], parameters_unchanged=True))


def stats(rows, method, truth='upstream_gt'):
    rr = [r['predictions'][method][truth] for r in rows]
    fixed = [p for r, p in zip(rows, rr) if r['predictions']['baseline'][truth]['success']]
    full = [r['predictions']['absolute-42'][truth] for r in rows]
    return dict(n=len(rows), main=sum(p['success'] for p in rr), strict=sum(p['strict'] for p in rr),
                main_percent=100*sum(p['success'] for p in rr)/len(rows), strict_percent=100*sum(p['strict'] for p in rr)/len(rows),
                fixed_baseline_success_n=len(fixed), fixed_mean_rte=float(np.mean([p['rte'] for p in fixed])),
                fixed_mean_rre=float(np.mean([p['rre'] for p in fixed])),
                full_recovered=sum(b['success'] and not p['success'] for p, b in zip(rr, full)),
                full_lost=sum(p['success'] and not b['success'] for p, b in zip(rr, full)))


def report(root, plan):
    scenes = {}
    for scene, cohort in plan['scenes'].items():
        folder = root / 'evaluation' / scene
        rows = [read(p) for p in sorted((folder / 'rows').glob('*.json'))]
        if not rows: continue
        assert len({r['id'] for r in rows}) == len(rows)
        history = [r for r in rows if r['history_detail'] is not None]
        disjoint = [r for r in rows if r['training_observations_disjoint']]
        scenes[scene] = dict(done=len(rows), planned=cohort['queries'], completed=(folder / 'complete.json').exists(),
            core={m: stats(rows, m) for m in (*CORE_METHODS, 'untrained-history')},
            fixed_budget_current_only=stats(rows, 'current-only-last256'),
            core_training_disjoint={m: stats(disjoint, m) for m in CORE_METHODS} if disjoint else None,
            history_done=len(history), history_planned=cohort['history_queries'],
            history={m: stats(history, m) for m in HISTORY_METHODS} if history else {},
            control_severe=sum(bool(r['control_severe']) for r in rows),
            old32_reproductions=sum(bool(r['history_detail'] and r['history_detail'].get('reproduced_previous_32_case')) for r in rows),
            complete_method_replays=sum(r['complete_method_replay'] is not None for r in rows))
    save_json(root / 'summary.json', dict(scenes=scenes, checkpoint=read(root / 'selected-current-checkpoint.json') if (root / 'selected-current-checkpoint.json').exists() else None,
              all_complete=len(scenes) == len(plan['scenes']) and all(s['completed'] for s in scenes.values()),
              main_threshold='RTE<2m and RRE<5deg', strict_threshold='RTE<1m and RRE<2deg',
              failed_controls_retained=True, no_git_commit_or_push=True))
    print({s: dict(done=v['done'], planned=v['planned'], core={m:(x['main'],x['strict']) for m,x in v['core'].items()},
                       history={m:(x['main'],x['strict'],x['n']) for m,x in v['history'].items()}) for s,v in scenes.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=('freeze', 'run', 'report')); parser.add_argument('--scene')
    args = parser.parse_args(); cfg, root, plan = freeze()
    if args.stage == 'run':
        scenes = [args.scene] if args.scene else cfg['core_scenes']
        assert set(scenes) <= set(cfg['core_scenes'])
        for scene in scenes:
            run_scene(scene, cfg, root, plan)
            torch.cuda.empty_cache()
    if args.stage != 'freeze': report(root, plan)


if __name__ == '__main__':
    main()
