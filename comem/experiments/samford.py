"""Disk-backed Samford inference, with observations and offline labels separated."""

from collections import OrderedDict
import json
from pathlib import Path
import time

import numpy as np
import open3d as o3d
import torch
from sklearn.neighbors import KDTree

from comem.evaluation.candidates import FrozenCloudCache, save_json
from comem.evaluation.temporal_alignment import pose_errors
from comem.models import CoarseMemoryAdapter
from comem.models.memory_candidate_reranker import MemoryCandidateReranker
from comem.runtime.temporal_geometry_memory import build_geometry_memory
from comem.training.coarse import load_frozen_base, sha256_file, memory_features
from comem.training.ranking import pack_inputs
from dataset.dataset_utils import create_batch
from comem.experiments.samford_msgv import bounded_msgv
from misc.torch_utils import to_device, set_seed


REPO = Path(__file__).resolve().parents[2]
ROOT = Path('/output/hotfloc/samford-v1')


def read(path):
    return json.loads(Path(path).read_text())


def save_tensor(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


class SamfordRunner:
    def __init__(self, index_required=True):
        set_seed(42)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.cfg = read(REPO/'config/hotfloc/samford-v1.json')
        self.index = read(ROOT/('scene-index.json' if index_required else 'metadata-plan.json'))
        self.dataset = Path(self.cfg['dataset_root'])
        self.base, self.params, self.provenance = load_frozen_base(REPO)
        if torch.det(torch.eye(3, device='cuda')).item() != 1.:
            raise RuntimeError('CUDA linear algebra initialization failed')
        if self.params.gravity_align or self.params.remove_height_offset or self.params.local.icp_eval:
            raise ValueError('Samford inference must not use GT preprocessing or ICP')
        self.base_digest = sha256_file(REPO/'third_party/HOTFLoc/weights/hotfloc++_cs-wild-places_stage2_e60.ckpt')
        self.cache = FrozenCloudCache(self.base, self.params, ROOT/'clouds', self.provenance)
        self.loaded = OrderedDict()
        self.rerank_report = {'scene': 'Samford', 'verify_rerank_cpu': False}
        self.coarse_models, self.ranking_models = {}, {}

    def cloud(self, name):
        if name not in self.loaded:
            row = self.cache.encode(str(self.dataset), name)
            self.loaded[name] = row
            if len(self.loaded) > 24:
                self.loaded.popitem(last=False)
        else:
            self.loaded.move_to_end(name)
        return self.loaded[name]

    def history(self, name, task):
        return self.index['full_history' if task == 'full' else 'adaptation_history'][name]

    def jobs(self, task):
        if task == 'full':
            return [('full', name) for name in self.index['query_files']]
        return [(split, name) for split, names in self.index['adaptation_queries'].items() for name in names]

    def observation(self, cloud):
        batch = to_device(create_batch([cloud['input_points']], self.params.model_params.quantizer, self.params),
                          'cuda', construct_octree_neigh=True)
        return batch, None if cloud['shift_and_scale'] is None else cloud['shift_and_scale'].cuda(), to_device(cloud['local'], 'cuda')

    @torch.no_grad()
    def predict(self, source, reference, *, adapter=None, mode='memory', history=(), labels_transform=None):
        source, reference = self.cloud(source) if isinstance(source, str) else source, self.cloud(reference) if isinstance(reference, str) else reference
        sb, ss, sf = self.observation(source)
        rb, rs, rf = self.observation(reference)
        pair = {'anc_batch': sb, 'pos_batch': rb, 'anc_shift_and_scale': ss, 'pos_shift_and_scale': rs,
                'anc_local_feats': sf, 'pos_local_feats': rf}
        enhanced = None
        if adapter is not None:
            sample = {'query': {'features': source['features'].cuda()},
                      'history': [{'features': self.cloud(h)['features'].cuda()} for h in history]}
            enhanced = memory_features(adapter, sample, mode)[0]
        if labels_transform is not None:
            # This branch is offline TRAIN/VALIDATION label generation only.
            if adapter is not None:
                raise ValueError('Supervision generation must use original features')
            pair['transform'] = torch.tensor(labels_transform, dtype=torch.float32, device='cuda')[None]
            prediction = self.base(pair)[0]
        else:
            prediction = self.base.predict_pair(pair, query_coarse_transform=(lambda x: enhanced) if enhanced is not None else None)[0]
        return prediction

    @torch.no_grad()
    def pair(self, query, reference, label, *, adapter=None, mode='memory', history=(), task='full'):
        qkey = Path(query).stem
        folder = ROOT/'pairs'/task/label
        path = folder/(qkey+'--'+Path(reference).stem+'.json')
        if path.exists():
            result = read(path)
            if result['query'] != query or result['reference'] != reference:
                raise ValueError('Pair identity collision')
            return result
        start = time.perf_counter()
        prediction = self.predict(query, reference, adapter=adapter, mode=mode, history=history)
        estimated = prediction['estimated_transform'].cpu().numpy()
        truth = np.linalg.inv(np.asarray(self.index['observations'][reference]['pose'])) @ np.asarray(self.index['observations'][query]['pose'])
        result = {'id': query, 'query': query, 'reference': reference, 'method': label,
                  'estimated': estimated.tolist(), 'truth_for_evaluation_only': truth.tolist(),
                  **pose_errors(estimated, truth), 'seconds': time.perf_counter()-start,
                  'gt_in_prediction_inputs': False, 'source_cache_sha256': sha256_file(self.cache.path(str(self.dataset), query)),
                  'reference_cache_sha256': sha256_file(self.cache.path(str(self.dataset), reference))}
        save_json(path, result)
        return result

    def load_frozen_heads(self):
        for mode, path in self.cfg['frozen_coarse_checkpoints'].items():
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint['metadata']['baseline'] != self.provenance:
                raise ValueError('Frozen coarse head encoder mismatch')
            model = CoarseMemoryAdapter(**checkpoint['metadata']['architecture']).cuda().eval()
            model.load_state_dict(checkpoint['adapter_state_dict'], strict=True)
            self.coarse_models[mode] = model.requires_grad_(False)
        for mode, path in self.cfg['frozen_ranking_checkpoints'].items():
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint['metadata']['provenance'] != self.provenance:
                raise ValueError('Frozen ranking head encoder mismatch')
            model = MemoryCandidateReranker(**checkpoint['metadata']['config']['model']).cuda().eval()
            model.load_state_dict(checkpoint['model'], strict=True)
            self.ranking_models[mode] = model.requires_grad_(False)

    @torch.no_grad()
    def evidence(self, task):
        galleries = {'full': self.index['reference_files']} if task == 'full' else self.index['adaptation_galleries']
        trees = {}
        for split, names in galleries.items():
            descriptors = np.stack([self.cloud(name)['global'].numpy() for name in names])
            trees[split] = KDTree(descriptors)
        rows = []
        jobs = self.jobs(task)
        start = time.perf_counter()
        for i, (split, name) in enumerate(jobs):
            path = ROOT/'evidence'/task/(Path(name).stem+'.json')
            if path.exists():
                row = read(path)
                if row['scene_index_sha256'] != sha256_file(ROOT/'scene-index.json'):
                    raise ValueError('Candidate evidence belongs to another split')
            else:
                q = self.cloud(name)
                _, indices = trees[split].query(q['global'].numpy()[None], k=self.cfg['top_k'])
                refs = [galleries[split][j] for j in indices[0]]
                scores = bounded_msgv(self.base, self.params, q, [self.cloud(f) for f in refs],
                                      self.rerank_report,
                                      lambda: save_json(ROOT/'rerank-equivalence.json', self.rerank_report)).tolist()
                history = self.history(name, task)
                # Offline retrieval diagnostics, computed only after candidates and MSGV scores exist.
                qxy = np.asarray(self.index['observations'][name]['pose'])[:2, 3]
                distances = [float(np.linalg.norm(qxy-np.asarray(self.index['observations'][f]['pose'])[:2, 3])) for f in refs]
                row = {'id': name, 'query': name, 'split': split, 'condition': 'samford-'+task,
                       'history': history, 'references': refs, 'candidate_indices': indices[0].tolist(),
                       'msgv_scores': scores, 'baseline_position': int(np.argmax(scores)),
                       'candidate_xy_distances_for_evaluation_only': distances,
                       'query_cache': str(self.cache.path(str(self.dataset), name)),
                       'history_cache': [str(self.cache.path(str(self.dataset), f)) for f in history],
                       'reference_cache': [str(self.cache.path(str(self.dataset), f)) for f in refs],
                       'scene_index_sha256': sha256_file(ROOT/'scene-index.json'),
                       'retrieval_uses_gt': False, 'provenance': self.provenance}
                save_json(path, row)
            rows.append(row)
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(f'Samford {task} MSGV {i+1}/{len(jobs)}; {time.perf_counter()-start:.1f}s', flush=True)
        save_json(ROOT/f'{task}-evidence.json', {'status': 'passed', 'queries': len(rows), 'rows': rows,
                  'scene_index_sha256': sha256_file(ROOT/'scene-index.json'), 'provenance': self.provenance})
        return rows

    @torch.no_grad()
    def geometry(self, row, reference, *, latest=False, task='full'):
        query = row['query']
        condition = 'geometry-latest' if latest else 'geometry-all'
        path = ROOT/'geometry'/task/(Path(query).stem+'--'+condition+'--'+Path(reference).stem+'.json')
        if path.exists():
            return read(path)
        hnames = row['history'][-1:] if latest else row['history']
        histories = []
        for h, name in enumerate(hnames):
            pairpath = ROOT/'relative'/(Path(name).stem+'--'+Path(query).stem+'.json')
            if pairpath.exists():
                relative = read(pairpath)
            else:
                prediction = self.predict(name, query)
                estimated = prediction['estimated_transform'].cpu().numpy()
                truth = np.linalg.inv(np.asarray(self.index['observations'][query]['pose'])) @ np.asarray(self.index['observations'][name]['pose'])
                relative = {'history': name, 'current': query, 'estimated': estimated.tolist(),
                            'truth_for_evaluation_only': truth.tolist(), **pose_errors(estimated, truth)}
                save_json(pairpath, relative)
            histories.append({'points': np.asarray(o3d.io.read_point_cloud(str(self.dataset/name)).points),
                              'estimated_history_to_current': relative['estimated'], 'history_index': h,
                              'age_seconds': self.index['observations'][query]['timestamp']-self.index['observations'][name]['timestamp']})
        points = np.asarray(o3d.io.read_point_cloud(str(self.dataset/query)).points)
        fused = build_geometry_memory(points, histories, self.cfg['geometry_memory']['voxel_m'], self.cfg['geometry_memory']['radius_m'])
        # A fused encoding can be shared across references, but only within this task/history policy.
        folder = ROOT/'processed'/task
        folder.mkdir(parents=True, exist_ok=True)
        cloudname = Path(query).stem+'--'+condition+'.pcd'
        sourcepath = folder/cloudname
        if not sourcepath.exists():
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(fused['points'])
            if not o3d.io.write_point_cloud(str(sourcepath), cloud, compressed=True):
                raise IOError('Cannot save fused input')
        q = self.cache.encode(str(folder), cloudname)
        prediction = self.predict(q, self.cloud(reference))
        estimated = prediction['estimated_transform'].cpu().numpy()
        truth = np.linalg.inv(np.asarray(self.index['observations'][reference]['pose'])) @ np.asarray(self.index['observations'][query]['pose'])
        result = {'id': query, 'query': query, 'reference': reference, 'method': condition,
                  'estimated': estimated.tolist(), 'truth_for_evaluation_only': truth.tolist(),
                  **pose_errors(estimated, truth), 'current_point_count': len(points),
                  'input_point_count': len(fused['points']), 'history_count': len(histories),
                  'statistics': fused['statistics'], 'gt_aligned_inputs': False,
                  'processed_file': str(sourcepath), 'encoding_file': str(self.cache.path(str(folder), cloudname))}
        save_json(path, result)
        return result
