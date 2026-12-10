#!/usr/bin/env python3
"""Paired, per-process fixed-reference latency and CUDA memory for the paper."""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from comem.evaluation.candidates import FrozenCloudCache, save_json
from comem.experiments import final_registration_v10 as fine
from comem.experiments.geotransformer_memory import predict_history
from comem.experiments.samford import REPO, read
from comem.models.current_competition_precenter_v3 import graph
from comem.runtime.hypothesis_preserving_fusion import fuse_with_retained_hypotheses
from comem.runtime.joint_correspondence_evidence import fuse_correspondence_evidence
from comem.training.coarse import sha256_file

import importlib.util

ROOT = Path('/output/hotfloc')
OUTPUT = ROOT / 'comem-fine-paper-runtime-v2'
ARCHIVE = ROOT / 'geotransformer-full-benchmark-v1'
SOURCES = {
    'qcat': ARCHIVE / 'qcat',
    'riverside': ROOT / 'final-registration-v10/riverside',
    'dcc': ROOT / 'final-registration-v10/dcc',
}
METHODS = ('baseline', 'untrained-history', 'memory-42', 'absolute-42')


def load_driver():
    script = REPO / 'scripts/run-hotfloc-backend-full-v1.py'
    spec = importlib.util.spec_from_file_location('frozen_original', script)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def archive_row(scene, query):
    return read(SOURCES[scene] / 'registration' / (Path(query).stem + '.json'))


def freeze(scene):
    manifest = ARCHIVE / scene / 'manifest.json'
    eligible = []
    for query in read(manifest)['queries']:
        if len(query['history']) != 3:
            continue
        row = archive_row(scene, query['id'])
        if row['original_radius_query_eligible']:
            eligible.append({'id': row['id'], 'history': row['history'], 'reference': row['reference']})
    count = 48
    # Uniform spacing along the acquisition order, independent of pose success.
    ids = np.linspace(0, len(eligible) - 1, count, dtype=int)
    warm = [job for i, job in enumerate(eligible) if i not in set(ids)][:3]
    plan = dict(scene=scene, eligible_k3=len(eligible), samples=[eligible[int(i)] for i in ids],
                warmup=warm, manifest_sha256=sha256_file(manifest), history=3,
                reference_policy='Archived reference, static map features cached. No retrieval or MSGV timing.',
                cached='All point-cloud features prepared outside time window; relative registration is recomputed.',
                online='Encode current and history from stored submaps, reading from disk with OS cache intact. '
                       'Temporary feature cache lives in RAM. Recompute relative registration.',
                memory='Maximum PyTorch CUDA bytes allocated from resident method weights and input through output. '
                       'Each method in its own fresh process.',
                methods=METHODS)
    path = OUTPUT / scene / 'plan.json'
    if path.exists():
        assert read(path) == {**plan, 'methods': list(METHODS)}
    else:
        save_json(path, plan)
    return plan


def synchronize_measure(function):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    value = function()
    torch.cuda.synchronize()
    return value, time.perf_counter() - start, int(torch.cuda.max_memory_allocated())


@torch.no_grad()
def benchmark(scene, method):
    plan = freeze(scene)
    driver = load_driver()
    runner = driver.Runner(scene, read(ARCHIVE / scene / 'manifest.json'), ARCHIVE / scene)
    config = read(REPO / 'config/hotfloc/geotransformer-full-benchmark-v1.json')
    release = read(REPO / 'config/hotfloc/final-registration-v10.json')
    hc = read(REPO / release['head_config'])
    budget = config['budget']
    relation = read(REPO / 'config/hotfloc/temporal-correspondence-geometry-v1.json')
    solver = dict(acceptance_radius=float(runner.base.fine_matching.acceptance_radius),
                  history_mass=1., refinements=5)

    untrained = driver.load_adapter(runner, config) if method != 'baseline' else None
    v1 = driver.load_adapter(runner, config,
        '/output/hotfloc/geotransformer-memory-v1/memory/best.pt'
    ) if method in ('memory-42', 'absolute-42') else None
    head = None
    if method == 'absolute-42':
        head = graph(hc).eval()
        head.load_state_dict(torch.load(release['head_checkpoints']['42'],
                                        map_location='cpu', weights_only=True)['model'])

    load_disk = runner.cloud
    qcat_a2 = {}
    if scene == 'qcat' and method == 'absolute-42':
        qcat_a2 = {row['id']: row for row in read(
            ROOT / 'absolute-expanded-v7/joint-within/step-256.json')['rows']
            if row['id'].startswith('QCAT/')}

    def predict(job, cache, online):
        query, reference = job['id'], job['reference']
        names = [query] + (job['history'] if untrained is not None else [])
        values = {reference: load_disk(reference)}
        if not online:
            values.update({name: load_disk(name) for name in names})
        else:
            assert cache is not None

        def run():
            if online:
                values.update({name: cache.encode(str(runner.dataset), name) for name in names})
            current, point_data = fine.capture_current(runner, query, reference)
            if method == 'baseline':
                return current['original']['estimated'].numpy()
            relative = {h: runner.predict(h, query)['estimated_transform'].cpu().tolist()
                        for h in job['history']}
            observed = fine.observed_views(runner, query, reference, job['history'],
                                           relative, current['original'], point_data, budget)
            if head is not None:
                obs, proposals, _ = fine.pack_observations(
                    runner.base, v1, untrained, observed, current,
                    relation, hc, budget['coarse_pairs'], solver)
                return fine.infer(runner.base, head, obs, proposals, hc, solver)['estimated']
            raw = {k: v.numpy() for k, v in current['original'].items()}
            groups = [predict_history(runner.base, untrained, observed, h, 'memory', budget['coarse_pairs'])
                      for h in observed['histories']]
            if v1 is None:
                return fuse_correspondence_evidence(raw, groups, **solver)['estimated']
            retained = [('retained-untrained-' + group['id'], group['estimated']) for group in groups]
            enhanced = [predict_history(runner.base, v1, observed, h, 'memory', budget['coarse_pairs'])
                        for h in observed['histories']]
            return fuse_with_retained_hypotheses(raw, enhanced, retained, **solver)['estimated']

        runner.cloud = values.__getitem__
        try:
            return synchronize_measure(run)
        finally:
            runner.cloud = load_disk

    rows = []
    for i, job in enumerate(plan['warmup'] + plan['samples']):
        # Preload CUDA kernels for both modes. Alternate their order on measured pairs.
        pair = {}
        for online in ((False, True) if i % 2 == 0 else (True, False)):
            with tempfile.TemporaryDirectory(dir='/dev/shm') as temporary:
                cache = FrozenCloudCache(runner.base, runner.params, temporary, runner.provenance) if online else None
                pose, seconds, memory = predict(job, cache, online)
                pair['online' if online else 'cached'] = dict(seconds=seconds, peak_bytes=memory)
            if not online:
                p_cached = np.asarray(pose)
            else:
                p_online = np.asarray(pose)
        if qcat_a2:
            prediction = qcat_a2[job['id']]
            assert prediction['reference'] == job['reference']
            expected = prediction['prediction']['estimated']
        else:
            expected = archive_row(scene, job['id'])['predictions'][method]['estimated']
        assert np.max(np.abs(p_cached - expected)) < 1e-5, (job['id'], method, 'archive mismatch')
        assert np.max(np.abs(p_online - p_cached)) < 1e-6, (job['id'], method, 'encoding mismatch')
        if i >= len(plan['warmup']):
            rows.append(dict(id=job['id'], **pair))
            print(f'{scene} {method} {len(rows)}/{len(plan["samples"])}', flush=True)
    save_json(OUTPUT / scene / (method + '.json'), dict(
        rows=rows, method=method, scene=scene, gpu=torch.cuda.get_device_name(),
        cuda_version=torch.version.cuda, torch_version=torch.__version__, threads=torch.get_num_threads(),
        provenance=runner.provenance, pose_replayed=True, history=0 if method == 'baseline' else 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene', choices=SOURCES)
    parser.add_argument('method', choices=METHODS)
    args = parser.parse_args()
    benchmark(args.scene, args.method)
