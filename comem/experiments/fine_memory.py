"""Fine-scale memory with frozen original retrieval, coarse pairs and coordinates."""

from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree

from comem.experiments.samford import read
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.evaluation.temporal_alignment import rigid_matrix
from geotransformer.modules.ops import point_to_node_partition, index_select
from misc.poses import invert_pose


INPUT_KEYS = ('current_features', 'neighbor_features', 'neighbor_squared_distances',
              'neighbor_ages', 'neighbor_masks')


def local_neighbors(query, memories, count, radius):
    """No GT, reference transform, success flag or result-dependent filtering."""
    features = torch.cat([m['features'] for m in memories]) if memories else query['features'][:0]
    points = torch.cat([m['points'] for m in memories]) if memories else query['points'][:0]
    ages = torch.cat([torch.full((len(m['points']),), m['age']) for m in memories]) if memories else torch.empty(0)
    n = len(query['points'])
    indices = np.zeros((n, count), dtype=np.int64)
    distance2 = np.zeros((n, count), dtype=np.float32)
    masks = np.zeros((n, count), dtype=bool)
    if len(points):
        k = min(count, len(points))
        distances, ids = cKDTree(points.numpy()).query(query['points'].numpy(), k=k, workers=1)
        distances, ids = np.asarray(distances).reshape(n, k), np.asarray(ids).reshape(n, k)
        indices[:, :k] = ids
        distance2[:, :k] = distances**2
        masks[:, :k] = distances <= radius
    return {'features': features, 'ages': ages, 'indices': torch.from_numpy(indices),
            'squared_distances': torch.from_numpy(distance2), 'masks': torch.from_numpy(masks)}


@torch.no_grad()
def prepare_inputs(runner, row, cfg):
    query, reference = row['id'], row['reference']
    prediction = runner.predict(query, reference)  # Observation-only inference, NEVER labels.
    base = runner.base
    qp, rp = prediction['anc_points_fine'], prediction['pos_points_fine']
    qc, rc = prediction['anc_points_coarse'], prediction['pos_points_coarse']
    # Reconstruct the exact original KNN patch indices, never derive from GT.
    if base.octree_partition:
        raise ValueError('This version implements the pinned original KNN partition only')
    _, qm, qi, qmask = point_to_node_partition(qp, qc, base.num_points_in_patch)
    _, rm, ri, rmask = point_to_node_partition(rp, rc, base.num_points_in_patch)
    qnodes, rnodes, coarse_scores = base.coarse_matching(prediction['anc_feats_coarse'],
        prediction['pos_feats_coarse'], qm, rm)
    if not torch.equal(qnodes, prediction['anc_node_corr_indices']) or not torch.equal(rnodes, prediction['pos_node_corr_indices']):
        raise ValueError('Reconstructed original coarse path differs')
    qi, ri, qmask, rmask = qi[qnodes], ri[rnodes], qmask[qnodes], rmask[rnodes]
    qpoints = index_select(torch.cat([qp, torch.zeros_like(qp[:1])]), qi, dim=0)
    rpoints = index_select(torch.cat([rp, torch.zeros_like(rp[:1])]), ri, dim=0)
    for a, b in [(qpoints, prediction['anc_node_corr_knn_points']), (rpoints, prediction['pos_node_corr_knn_points']),
                 (qmask, prediction['anc_node_corr_knn_masks']), (rmask, prediction['pos_node_corr_knn_masks'])]:
        if not torch.equal(a, b):
            raise ValueError('Fine patch coordinate or mask differs')
    current = {'features': prediction['anc_feats_fine'].cpu(), 'points': qp.cpu()}
    memories, repeated, relatives = [], [], {}
    for name in row['history']:
        age = float(Path(query).stem)-float(Path(name).stem)
        if not np.isfinite(age) or age <= 0:
            raise ValueError('History must precede current query')
        paths = [Path(p) for p in row['relative_sha256'] if Path(p).name == Path(name).stem+'--'+Path(query).stem+'.json']
        if len(paths) != 1:
            raise ValueError('Exact frozen predicted relative pose required')
        relative = read(paths[0])
        if relative['history'] != name or relative['current'] != query:
            raise ValueError('Relative identity mismatch')
        cloud = runner.cloud(name)
        hp = cloud['points'][base.depth_fine]
        hf = base.fine_feat_decoder(cloud['local'][base.depth_fine].cuda()).cpu()
        count = min(cfg['tokens_per_history'], len(hp), len(current['points']))
        hids = spatial_budget_indices(hp.numpy(), count, seed=42, cell_m=1.)
        qids = spatial_budget_indices(current['points'].numpy(), count, seed=42, cell_m=1.)
        t = torch.tensor(rigid_matrix(relative['estimated']), dtype=hp.dtype)
        memories.append({'features': hf[hids], 'points': hp[hids]@t[:3, :3].T+t[:3, 3], 'age': age})
        repeated.append({'features': current['features'][qids], 'points': current['points'][qids], 'age': age})
        relatives[str(paths[0])] = row['relative_sha256'][str(paths[0])]
    inputs = {'id': query, 'reference': reference, 'history': row['history'], 'current_features': current['features'],
        'reference_features': prediction['pos_feats_fine'].cpu(), 'query_indices': qi.cpu(), 'reference_indices': ri.cpu(),
        'query_masks': qmask.cpu(), 'reference_masks': rmask.cpu(), 'query_points': qpoints.cpu(),
        'reference_points': rpoints.cpu(), 'coarse_scores': coarse_scores.cpu(),
        'query_nodes': qnodes.cpu(), 'reference_nodes': rnodes.cpu(),
        'baseline_estimated': prediction['estimated_transform'].cpu(),
        'neighbors': {mode: local_neighbors(current, mem, cfg['neighbors'], cfg['radius_m'])
                      for mode, mem in [('memory', memories), ('current-only', repeated)]}}
    return inputs


def model_inputs(sample, mode, device='cuda'):
    n = sample['neighbors'][mode]
    features, ages = n['features'], n['ages']
    if not len(features):
        # Padding entities masked false; model has an exact empty-history skip.
        features = sample['current_features'].new_zeros((1, sample['current_features'].shape[-1]))
        ages = torch.zeros(1)
    return {'current_features': sample['current_features'].to(device),
        'neighbor_features': features[n['indices']].to(device),
        'neighbor_squared_distances': n['squared_distances'].to(device),
        'neighbor_ages': ages[n['indices']].to(device), 'neighbor_masks': n['masks'].to(device)}


def scores_for(base, sample, enhanced, patch_ids=None):
    def select(name):
        x = sample[name]
        return (x if patch_ids is None else x[patch_ids]).to(enhanced.device)
    qf = torch.cat([enhanced, torch.zeros_like(enhanced[:1])])
    rf = sample['reference_features'].to(enhanced.device)
    rf = torch.cat([rf, torch.zeros_like(rf[:1])])
    q = index_select(qf, select('query_indices'), dim=0)
    r = index_select(rf, select('reference_indices'), dim=0)
    logits = torch.einsum('bnd,bmd->bnm', q, r)/enhanced.shape[-1]**.5
    return base.optimal_transport(logits, select('query_masks'), select('reference_masks'))


@torch.no_grad()
def solve(base, sample, scores):
    device = scores.device
    result = base.fine_matching(*[sample[k].to(device) for k in
        ('query_points', 'reference_points', 'query_masks', 'reference_masks')],
        scores if base.fine_matching.use_dustbin else scores[:, :-1, :-1], sample['coarse_scores'].to(device))
    return {'estimated': invert_pose(result[3]), 'query_corr': result[0], 'reference_corr': result[1],
            'corr_scores': result[2]}
