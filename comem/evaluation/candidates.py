"""Frozen candidate evidence; inference features and offline geometry labels stay separate."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from comem.training.coarse import sha256_file
from dataset.dataset_utils import make_eval_collate_fn, make_eval_dataset, create_batch
from misc.torch_utils import to_device
from models.octree import get_octant_centroids_from_points


def save_json(path, value):
    path = Path(path)
    if path.suffix.lower() != '.json':
        raise ValueError('JSON reports require a .json destination; refusing to overwrite another artifact type')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class FrozenCloudCache:
    def __init__(self, base, params, root, provenance):
        self.base, self.params = base, params
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.provenance = provenance
        self.collate = make_eval_collate_fn(params.model_params.quantizer, params)
        self._verified = set()

    def path(self, dataset_root, file):
        key = hashlib.sha256((str(dataset_root) + '/' + file).encode()).hexdigest()
        return self.root / (key + '.pt')

    @torch.no_grad()
    def encode(self, dataset_root, file):
        path = self.path(dataset_root, file)
        if path.exists():
            row = torch.load(path, map_location='cpu', weights_only=True)
            if row['provenance'] != self.provenance or row['file'] != file:
                raise ValueError('Incompatible frozen cloud cache')
            if path not in self._verified:
                if sha256_file(Path(dataset_root) / file) != row['source_sha256']:
                    raise ValueError('Source cloud changed after feature caching')
                self._verified.add(path)
            return row
        self.params.dataset_folder = str(dataset_root)
        dataset = make_eval_dataset(self.params, {0: {'query': file}})
        observed = to_device(self.collate([dataset[0]]), 'cuda', construct_octree_neigh=True)
        encoded = self.base.hotformerloc_global(observed['batch'])
        points = {}
        for depth in encoded['local']:
            xyz = get_octant_centroids_from_points(observed['batch']['points'], depth, self.base.quantizer)
            if observed['shift_and_scale'] is not None:
                xyz = self.base.batch_unnormalize(xyz, observed['shift_and_scale'],
                                                observed['batch']['octree'], depth)
            points[depth] = xyz.cpu()
        row = {'file': file, 'provenance': self.provenance,
               'source_sha256': sha256_file(Path(dataset_root) / file),
               'global': encoded['global'][0].cpu(),
               'local': {d: f.cpu() for d, f in encoded['local'].items()},
               'features': self.base.coarse_feat_decoder[0](encoded['local'][self.base.depth_coarse[0]]).cpu(),
               'points': points, 'input_points': observed['batch']['points'].points.cpu(),
               'shift_and_scale': None if observed['shift_and_scale'] is None else observed['shift_and_scale'].cpu()}
        assert all(torch.isfinite(v).all() for v in [row['global'], row['features'], *points.values()])
        torch.save(row, path)
        self._verified.add(path)
        return row


def geometry_coverage(query_xyz, reference_xyz, query_pose, reference_pose, radius=1.6):
    """GT-aligned fine-node coverage proxy, NOT registration success or volumetric overlap."""
    transform = np.linalg.inv(np.asarray(reference_pose, dtype=np.float64)) @ np.asarray(query_pose, dtype=np.float64)
    q = np.asarray(query_xyz, dtype=np.float64) @ transform[:3, :3].T + transform[:3, 3]
    r = np.asarray(reference_xyz, dtype=np.float64)
    forward = cKDTree(r).query(q)[0] < radius
    backward = cKDTree(q).query(r)[0] < radius
    return {'query_coverage': float(forward.mean()), 'reference_coverage': float(backward.mean()),
            'query_support': int(forward.sum())}


@torch.no_grad()
def msgv_scores(base, params, query, references):
    """Call the original MSGV with original local features and full-candidate padding."""
    rows = [query, *references]
    batch = create_batch([r['input_points'] for r in rows], params.model_params.quantizer, params)
    batch = to_device(batch, 'cuda', construct_octree_neigh=True)
    scales = None if query['shift_and_scale'] is None else torch.cat([r['shift_and_scale'] for r in rows]).cuda()
    output = base.rerank_inference(model_out={'local': to_device([r['local'] for r in rows], 'cuda')},
                                  shift_and_scale=scales, batch=batch)
    return output['scores'][0, :, 0].cpu()


def rank_metrics(scores, coverage, distances):
    """All-query denominator, with distance recall and geometry proxy explicitly distinguished."""
    scores, coverage, distances = map(np.asarray, (scores, coverage, distances))
    order = np.argsort(-scores, axis=1, kind='stable')
    top = order[:, 0]
    index = np.arange(len(scores))
    result = {'queries': len(scores), 'mean_selected_query_coverage': float(coverage[index, top].mean())}
    for threshold in (10., 30.):
        result[f'within_{int(threshold)}m_top1_count'] = int((distances[index, top] <= threshold).sum())
        result[f'within_{int(threshold)}m_top1_fraction'] = float((distances[index, top] <= threshold).mean())
    for threshold in (.1, .2, .3):
        result[f'query_coverage_ge_{threshold}_top1_count'] = int((coverage[index, top] >= threshold).sum())
    return result
