#!/usr/bin/env python3
"""Original Wild backbone and separate record galleries, unchanged frozen memory controls."""

import argparse
from collections import OrderedDict
import importlib.util
from pathlib import Path
import pickle

import numpy as np
import torch

from comem.evaluation.candidates import save_json
from comem.evaluation.wild_cloud_cache import WildCloudCache
from comem.experiments.samford import REPO, SamfordRunner, read
from comem.training.coarse import parameter_digest, sha256_file
from dataset.dataset_utils import create_batch, make_eval_dataset, make_eval_collate_fn
from misc.torch_utils import to_device, set_seed
from misc.utils import TrainingParams
from models.model_factory import model_factory


ROOT = Path('/output/hotfloc/geotransformer-full-benchmark-v1')
DATA = Path('/datasets/hotfloc/Wild-Places/data')
CONFIG = REPO / 'third_party/HOTFLoc/config/config_hotfloc++_wild-places_stage2.txt'
MODEL_CONFIG = REPO / 'third_party/HOTFLoc/models/cfg_files/hotfloc++_wild-places_stage2_cfg.txt'
WEIGHT = REPO / 'third_party/HOTFLoc/weights/hotfloc++_wild-places_stage2_e60.ckpt'


def parameters():
    # Only an absolute local path is substituted; all numerical suite settings
    # remain byte-for-byte the values published in the original config.
    target = ROOT / 'wild-data-v1/original-config-local-path.txt'
    target.parent.mkdir(parents=True, exist_ok=True)
    text = CONFIG.read_text().replace('dataset_folder = ../data/wild_places/data', 'dataset_folder = ' + str(DATA))
    if target.exists() and target.read_text() != text:
        raise ValueError('Original Wild config changed')
    target.write_text(text)
    return TrainingParams(str(target), str(MODEL_CONFIG)), target


class WildRunner(SamfordRunner):
    def __init__(self, scene, data, out, device='cuda'):
        set_seed(42)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.dataset = Path(data['dataset_root'])
        self.loaded, self.urban = OrderedDict(), False
        self.params, config = parameters()
        self.base = model_factory(self.params)
        checkpoint = torch.load(WEIGHT, map_location='cpu', weights_only=False)
        self.base.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        self.base.to(device).eval().requires_grad_(False)
        if self.params.gravity_align or self.params.remove_height_offset:
            raise ValueError('Wild inference must not use pose alignment')
        self.provenance = {'weights_sha256': sha256_file(WEIGHT), 'model_config_sha256': sha256_file(MODEL_CONFIG),
            'data_config_sha256': sha256_file(config), 'published_data_config_sha256': sha256_file(CONFIG),
            'cache_semantics': 'wild-cartesian-before-cylindrical-conversion-v1'}
        self.cache = WildCloudCache(self.base, self.params, ROOT / 'wild-data-v1/clouds', self.provenance)


def manifest(scene, query_run, reference_run):
    if not (ROOT / 'wild-data-v1/prepared.json').exists():
        raise ValueError('Complete original Wild dataset must be prepared first')
    prefix = 'K' if scene == 'Karawatha' else 'V'
    qindex, rindex = int(query_run[-1]) - 1, int(reference_run[-1]) - 1
    if query_run == reference_run or query_run[:1] != prefix or reference_run[:1] != prefix:
        raise ValueError('Only distinct original records of the same forest are compared')
    database_file = DATA / (scene + '_evaluation_database.pickle')
    query_file = DATA / (scene + '_evaluation_query.pickle')
    with database_file.open('rb') as stream:
        databases = pickle.load(stream)
    with query_file.open('rb') as stream:
        queries = pickle.load(stream)
    all_query_inputs = list(databases[qindex].values())
    histories, previous = {}, []
    for row in all_query_inputs:
        name = row['query']
        timestamp = float(Path(name).stem)
        if previous and timestamp - previous[-1][1] > 3.:
            previous = []
        histories[name] = [name for name, _ in previous[-3:]]
        previous.append((name, timestamp))
    selected = queries[qindex]
    rows = [{'id': row['query'], 'pose': np.asarray(row['pose']).tolist(), 'history': histories[row['query']],
        'official_reference_record_has_3m_neighbor': bool(row[rindex])} for row in selected.values()]
    gallery = [{'id': row['query'], 'pose': np.asarray(row['pose']).tolist()} for row in databases[rindex].values()]
    if any(Path(row['id']).parts[1] != query_run for row in rows) or any(Path(row['id']).parts[1] != reference_run for row in gallery):
        raise ValueError('Original record index/order differs')
    sources = [database_file, query_file, ROOT / 'wild-data-v1/prepared.json', CONFIG, MODEL_CONFIG, WEIGHT,
        Path(__file__), REPO / 'comem/evaluation/wild_cloud_cache.py']
    return {'scene': f"wild-{scene.lower()}-{query_run.lower().replace('-', '')}-to-{reference_run.lower().replace('-', '')}",
        'dataset_root': str(DATA), 'queries': rows, 'gallery': gallery,
        'source_sha256': {str(path): sha256_file(path) for path in sources},
        'query_record': query_run, 'reference_record': reference_run,
        'official_radius_query_eligible_m': 3., 'engine_auxiliary_radius_flag_m': 30.,
        'scope': 'Complete original test-polygon queries of one Wild record against the entire distinct reference record. '
            'All twelve ordered pairs per forest are reported separately and macro-averaged; galleries never merged. '
            'Original cylindrical Wild stage2 backbone; only frozen Samford-trained memory additions transferred, no new training. '
            'Main original 3m query eligibility is reconstructed from saved nearest distances by the report; the unchanged engine auxiliary flag uses30m. '
            'Three causal earlier raw observations, gaps<=3s, estimated point-cloud relative poses only.'}


@torch.no_grad()
def equivalence(device):
    if device != 'cuda':
        raise ValueError('The installed fused octree depthwise convolution requires CUDA; CPU encoding is unsupported')
    plan = read(ROOT / 'download/wild-essential-v1/plan.json')
    cloud_names = []
    for row in plan['files']:
        if row.get('collection_id') == 58403 and '/Clouds_downsampled/' in row['source_path']:
            name = row['source_path'].lstrip('/')
            if (DATA / name).exists():
                cloud_names.append(name)
            if len(cloud_names) == 2:
                break
    if len(cloud_names) != 2:
        raise ValueError('Two verified original Wild clouds required for batch reconstruction audit')
    r = WildRunner('wild-compatibility', {'dataset_root': str(DATA)}, ROOT / 'wild-data-v1', device=device)
    outputs, original_observations, cached_clouds = [], [], []
    for name in cloud_names:
        dataset = make_eval_dataset(r.params, {0: {'query': name}})
        original = make_eval_collate_fn(r.params.model_params.quantizer, r.params)([dataset[0]])
        cached = r.cloud(name)
        rebuilt = create_batch([cached['input_points']], r.params.model_params.quantizer, r.params)
        if not torch.equal(original['batch']['points'].points, rebuilt['points'].points):
            raise ValueError('Cylindrical conversion/point clipping is not exactly equivalent')
        for depth in range(r.params.octree_depth + 1):
            if not torch.equal(original['batch']['octree'].keys[depth], rebuilt['octree'].keys[depth]):
                raise ValueError('Rebuilt Wild octree keys differ')
        observed = to_device(original, device, construct_octree_neigh=True)
        original_observations.append(observed)
        cached_clouds.append(cached)
        encoded = r.base.hotformerloc_global(observed['batch'])
        if not torch.equal(encoded['global'][0].cpu(), cached['global']):
            raise ValueError('Cached global descriptor differs from original encoder')
        if any(not torch.equal(encoded['local'][d].cpu(), cached['local'][d]) for d in encoded['local']):
            raise ValueError('Cached local features differ from original encoder')
        # Demonstrate that treating already cylindrical points as Cartesian
        # would really change the batch, preventing a vacuous equivalence check.
        wrong = create_batch([original['batch']['points'].points.cpu()], r.params.model_params.quantizer, r.params)
        outputs.append({'id': name, 'points': len(cached['input_points']), 'source_sha256': cached['source_sha256'],
            'original_and_rebuilt_octree_points_bitwise_equal': True, 'all_octree_keys_bitwise_equal': True,
            'global_and_all_local_features_bitwise_equal': True,
            'double_conversion_changes_points': not torch.equal(wrong['points'].points, rebuilt['points'].points)})
    a, b = original_observations
    original_local = [r.base.hotformerloc_global(item['batch'])['local'] for item in original_observations]
    pair = {'anc_batch': a['batch'], 'pos_batch': b['batch'], 'anc_shift_and_scale': a['shift_and_scale'],
        'pos_shift_and_scale': b['shift_and_scale'], 'anc_local_feats': original_local[0], 'pos_local_feats': original_local[1]}
    direct = r.base.predict_pair(pair)[0]
    restored = r.predict(cached_clouds[0], cached_clouds[1])
    for key in ('estimated_transform', 'anc_corr_points', 'pos_corr_points', 'corr_scores'):
        if not torch.equal(direct[key], restored[key]):
            raise ValueError('Original uncached pair prediction differs from reconstructed cached pair: ' + key)
    save_json(ROOT / f'wild-data-v1/cache-equivalence-{device}.json', {'status': 'passed', 'device': device,
        'cases': outputs, 'original_backbone_sha256': parameter_digest(r.base), 'provenance': r.provenance,
        'uncached_vs_cached_estimate_and_correspondences_bitwise_equal': True,
        'source_sha256': {str(Path(__file__)): sha256_file(__file__),
            str(REPO / 'comem/evaluation/wild_cloud_cache.py'): sha256_file(REPO / 'comem/evaluation/wild_cloud_cache.py')}})
    print({'stage': 'original-Wild-cache-equivalence', 'status': 'passed', 'device': device}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['equivalence', 'freeze', 'run', 'encode'])
    parser.add_argument('--scene', choices=['Karawatha', 'Venman'])
    parser.add_argument('--query-run')
    parser.add_argument('--reference-run')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.stage == 'equivalence':
        equivalence(args.device)
    else:
        if not args.scene or not args.query_run or not args.reference_run:
            parser.error('A forest and distinct query/reference records are required')
        data = manifest(args.scene, args.query_run, args.reference_run)
        spec = importlib.util.spec_from_file_location('unchanged_wild_backend_engine', REPO / 'scripts/run-hotfloc-backend-full-v1.py')
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        engine.manifest = lambda scene, cfg: data
        engine.Runner = WildRunner
        if args.stage == 'freeze':
            engine.freeze(data['scene'])
        elif args.stage == 'run':
            if read(ROOT / 'wild-data-v1/cache-equivalence-cuda.json')['status'] != 'passed':
                raise ValueError('Verify original Wild GPU input/cache equivalence before evaluation')
            engine.run(data['scene'], limit=args.limit)
        else:
            r = WildRunner(data['scene'], data, ROOT / data['scene'])
            for index, row in enumerate(data['gallery']):
                r.cloud(row['id'])
                if (index + 1) % 128 == 0 or index + 1 == len(data['gallery']):
                    print({'stage': 'Wild-map-encoding', 'record': args.reference_run, 'done': index + 1, 'total': len(data['gallery'])}, flush=True)
