#!/usr/bin/env python3
"""Evaluate one full CS ground record against the archived complete aerial map."""
import argparse
from functools import lru_cache
import fcntl
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from sklearn.neighbors import KDTree
import torch

from comem.evaluation.candidates import FrozenCloudCache, save_json
from comem.evaluation.temporal_alignment import pose_errors
from comem.experiments import final_registration_v10 as fine
from comem.experiments.exact_msgv import ExactFullPoolMSGV
from comem.experiments.samford import REPO, read
from comem.training.coarse import parameter_digest, sha256_file
from misc.poses import relative_pose


ROOT = Path('/output/hotfloc/comem-fine-cs-forest-full-v1')
PARENT = ROOT.parent / 'final-registration-v10'
TRAINING = ROOT.parent / 'absolute-expanded-v7/selection.json'


def sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, REPO / 'scripts' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_egonn():
    egonn = sibling('egonn_original', 'run-hotfloc-paper-egonn.py')
    assert sha256_file(egonn.WEIGHT) == egonn.WEIGHT_SHA
    config = ROOT.parent / 'comem-fine-paper-egonn-v1/resolved-egonn-config.txt'
    previous_plan = read(config.parent / 'egonn/plan.json')
    assert sha256_file(config) == previous_plan['resolved_config_sha256']
    params = egonn.TrainingParams(str(config), str(egonn.MODEL_CONFIG))
    assert params.remove_height_offset and not params.gravity_align and not params.normalize_points
    checkpoint = torch.load(egonn.WEIGHT, map_location='cpu', weights_only=False)
    model = egonn.model_factory(params)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.cuda().eval().requires_grad_(False)

    @lru_cache(maxsize=512)
    def features(dataset, name):
        params.dataset_folder = dataset
        loader = egonn.make_eval_dataset(params, {0: {'query': name}})
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            points, _, shift = loader[0]
        batch = egonn.create_batch([points], params.model_params.quantizer, params)
        _, local = egonn.compute_embedding(model, egonn.to_device(batch, 'cuda'))
        return local['keypoints'][0], local['local_embedding'][0], shift.numpy()

    def predict(query_root, query, map_root, reference):
        a, af, ashift = features(query_root, query)
        b, bf, bshift = features(map_root, reference)
        pose, inliers, fitness = egonn.ransac_fn(a, b, af, bf)
        return egonn.raw_pose(pose, ashift, bshift), int(inliers), float(fitness)

    return predict, dict(weight_sha256=egonn.WEIGHT_SHA, config_sha256=sha256_file(config),
        model_config_sha256=sha256_file(egonn.MODEL_CONFIG), prior_runner_sha256=sha256_file(egonn.__file__))


def result(pose, raw, official):
    assert pose.shape == (4, 4) and np.isfinite(pose).all()
    return dict(estimated=pose.tolist(), raw=pose_errors(pose, raw), upstream_gt=pose_errors(pose, official))


@torch.no_grad()
def evaluate(out, manifest_path, scratch):
    manifest = read(manifest_path)
    name = 'cs-' + manifest['forest'].lower() + '-local'
    v10 = sibling('frozen_release', 'run-hotfloc-final-registration-v10.py')
    assert v10.check(PARENT)
    cfg = read(v10.CONFIG)
    seed = str(cfg['primary_head_seed'])
    runner, v1, untrained, heads, zero, hc, solver, relation, budget = v10.setup_runner(name,
        {**cfg, 'head_checkpoints': {seed: cfg['head_checkpoints'][seed]}}, ROOT)
    model = heads[seed]
    initial = [parameter_digest(m) for m in (runner.base, v1, model)]
    assert not runner.params.local.icp_eval and not runner.params.gravity_align and not runner.params.remove_height_offset
    path = Path(cfg['archive']) / name / 'manifest.json'
    map_data = read(path)
    map_root = str(runner.dataset)
    gallery = {g['id']: g['pose'] for g in map_data['gallery']}
    assert len(gallery) == (12383 if 'venman' in name else 17792)
    names = list(gallery)
    xy = np.array([np.asarray(gallery[n])[:2, 3] for n in names])
    xy_tree = KDTree(xy)
    predict_egonn, ego_config = load_egonn()
    audit = sibling('physical_overlap', 'audit-hotfloc-physical-overlap-v10.py')
    training = {audit.canonical(n) for r in read(TRAINING)['rows']['train']
                for n in [r['row']['id'], *r['row']['history']]}
    plan = dict(manifest_sha256=sha256_file(manifest_path), runner_sha256=sha256_file(__file__),
        parent_plan_sha256=sha256_file(PARENT / 'plan.json'), gallery_sha256=sha256_file(path),
        training_selection_sha256=sha256_file(TRAINING), overlap_audit_sha256=sha256_file(audit.__file__),
        backbone=runner.provenance, egonn=ego_config, top_k=20,
        method='Frozen CoMem-Fine A. Full original CPU MSGV. No GT inputs to predictions.',
        stop='New A above 10 m on a query successful for the original current or frozen V1 under either scoring truth.')
    plan_path = out / 'evaluate-plan.json'
    if plan_path.exists():
        assert read(plan_path) == plan
    else:
        save_json(plan_path, plan)
    plan_sha = sha256_file(plan_path)

    descriptors = []
    for n in names:
        cached = torch.load(str(runner.cache.path(map_root, n)), map_location='cpu', weights_only=True, mmap=True)
        assert cached['file'] == n and cached['provenance'] == runner.provenance
        descriptors.append(cached['global'].clone().numpy())
    tree = KDTree(np.stack(descriptors))
    rerank = ExactFullPoolMSGV(runner.base, runner.params)
    map_cloud = runner.cloud
    ground = manifest['dataset_root']
    ground_cache = FrozenCloudCache(runner.base, runner.params, scratch, runner.provenance)

    @lru_cache(maxsize=12)
    def ground_cloud(n):
        value = ground_cache.encode(ground, n)
        feature_path = ground_cache.path(ground, n)
        feature_path.unlink()
        ground_cache._verified.discard(feature_path)
        return value

    runner.cloud = lambda n: map_cloud(n) if n in gallery else ground_cloud(n)
    queries = manifest['queries']
    print(dict(stage='evaluate', record=manifest['run'], queries=len(queries), gallery=len(names)), flush=True)
    for i, q in enumerate(queries, 1):
        query = q['id']
        target = out / 'registration' / (Path(query).stem + '.json')
        if target.exists():
            assert read(target)['plan_sha256'] == plan_sha
            continue
        assert not (ROOT / 'STOPPED.json').exists()
        tick = time.perf_counter()
        cloud = runner.cloud(query)
        assert cloud['source_sha256'] == q['processed_sha256']
        _, indices = tree.query(cloud['global'].numpy()[None], k=20)
        top = [names[j] for j in indices[0]]
        scores = rerank.scores(cloud, [runner.cloud(n) for n in top])
        rank = torch.sort(scores, descending=True).indices.tolist()
        ref = top[rank[0]]
        current, output = fine.capture_current(runner, query, ref)
        history = q['history']
        relative = {h: runner.predict(h, query)['estimated_transform'].cpu().tolist() for h in history}
        observed = fine.observed_views(runner, query, ref, history, relative, current['original'], output, budget)
        obs, proposals, replay = fine.pack_observations(
            runner.base, v1, untrained, observed, current, relation, hc, budget['coarse_pairs'], solver)
        if i == 1:
            assert np.array_equal(fine.infer(runner.base, zero, obs, proposals, hc, solver)['estimated'],
                                  replay['estimated'])
        predicted = fine.infer(runner.base, model, obs, proposals, hc, solver)
        ego_pose, ego_inliers, ego_fitness = predict_egonn(ground, query, map_root, ref)
        qpose, rpose = np.asarray(q['pose']), np.asarray(gallery[ref])
        raw = relative_pose(qpose, rpose)
        # The CS loader uses unrefined pose metadata with a float32 cast.
        official = raw.astype(np.float32).astype(np.float64)
        nearest = float(xy_tree.query(qpose[None, :2, 3], k=1)[0][0, 0])
        predictions = {
            'baseline': result(current['original']['estimated'].numpy(), raw, official),
            'memory-42': result(replay['estimated'], raw, official),
            'absolute-42': result(predicted['estimated'], raw, official),
            'egonn': {**result(ego_pose, raw, official), 'inliers': ego_inliers, 'fitness': ego_fitness},
        }
        severe = [t for t in ('raw', 'upstream_gt')
                  if (predictions['baseline'][t]['success'] or predictions['memory-42'][t]['success'])
                  and predictions['absolute-42'][t]['rte'] > 10]
        save_json(target, dict(id=query, reference=ref, history=history, predictions=predictions,
            selected=predicted['selected'], retained_v1_pose=replay['estimated'].tolist(),
            relative_estimates=relative, top20=top, msgv_scores=scores.tolist(), original_msgv_order=rank,
            truth_for_evaluation_only=raw.tolist(), upstream_truth_for_evaluation_only=official.tolist(),
            original_radius_query_eligible=nearest <= 30., nearest_reference_xy_m=nearest,
            physical_training_overlap=any(audit.canonical(n) in training for n in [query, *history]),
            plan_sha256=plan_sha, seconds=time.perf_counter()-tick, severe=severe))
        if severe:
            save_json(ROOT / 'STOPPED.json', dict(record=manifest['run'], id=query, row_file=str(target),
                completed_queries_in_record=i, severe=severe, plan_sha256=plan_sha))
            return False
        if i % 10 == 0 or i in (1, len(queries)):
            progress = dict(stage='registration', record=manifest['run'], done=i, total=len(queries),
                            seconds=round(time.perf_counter()-tick, 2), id=query)
            save_json(out / 'evaluate-progress.json', progress)
            print(progress, flush=True)
    assert [parameter_digest(m) for m in (runner.base, v1, model)] == initial
    save_json(out / 'complete.json', dict(queries=len(queries), plan_sha256=plan_sha))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = ROOT / ('prepare-smoke' if args.smoke else 'records') / args.run
    with (ROOT / 'evaluate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (ROOT / 'STOPPED.json').exists(), 'Full-method severe-case stop recorded'
        if (out / 'complete.json').exists():
            return
        with TemporaryDirectory(prefix='ground-cache-', dir=out) as scratch:
            if not evaluate(out, out / 'prepared.json', scratch):
                raise SystemExit(3)


if __name__ == '__main__':
    main()
