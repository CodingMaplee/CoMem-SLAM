"""Observation-only independent history matching; current branch outputs stay immutable."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from comem.experiments.samford import read
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.training.coarse import sha256_file
from comem.training.fine_memory import fine_labels, fine_loss
from comem.training.geometry_supervision import geometry_targets, patch_geometry_loss
from geotransformer.modules.geotransformer import SuperPointMatching
from geotransformer.modules.ops import point_to_node_partition, index_select
from geotransformer.modules.registration import get_node_correspondences
from misc.poses import invert_pose


INPUT_KEYS = ('source_features', 'source_points', 'reference_features', 'reference_points',
    'current_features', 'current_points', 'estimated_source_to_current', 'age',
    'source_fine_features', 'reference_fine_features', 'source_fine_to_node', 'reference_fine_to_node')


def tensor_fingerprint(values):
    digest = hashlib.sha256()
    for name in sorted(values):
        tensor = values[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def cloud_view(runner, cloud, coarse_count, fine_count):
    depth = runner.base.depth_coarse[0]
    cp, fp = cloud['points'][depth], cloud['points'][runner.base.depth_fine]
    cids = spatial_budget_indices(cp.numpy(), coarse_count, seed=42, cell_m=1.)
    fids = spatial_budget_indices(fp.numpy(), fine_count, seed=42, cell_m=1.)
    fine = runner.base.fine_feat_decoder(cloud['local'][runner.base.depth_fine].cuda()).cpu()
    view = {'coarse_points': cp[cids], 'coarse_features': cloud['features'][cids],
            'fine_points': fp[fids], 'fine_features': fine[fids]}
    parent, masks, indices, knn_masks = point_to_node_partition(view['fine_points'].cuda(),
        view['coarse_points'].cuda(), runner.base.num_points_in_patch)
    points = index_select(torch.cat([view['fine_points'].cuda(), torch.zeros((1, 3), device='cuda')]), indices, dim=0)
    view.update({'fine_to_node': parent.cpu(), 'node_masks': masks.cpu(), 'knn_indices': indices.cpu(),
                 'knn_masks': knn_masks.cpu(), 'knn_points': points.cpu()})
    return view


def model_inputs(observations, history, mode, device='cuda'):
    source, ref, current = history[mode]['source'], observations['reference'], observations['context']
    values = {'source_features': source['coarse_features'], 'source_points': source['coarse_points'],
        'reference_features': ref['coarse_features'], 'reference_points': ref['coarse_points'],
        'current_features': current['features'], 'current_points': current['points'],
        'estimated_source_to_current': history[mode]['estimated_source_to_current'],
        'age': torch.tensor(history['age_seconds'], dtype=torch.float32),
        'source_fine_features': source['fine_features'], 'reference_fine_features': ref['fine_features'],
        'source_fine_to_node': source['fine_to_node'], 'reference_fine_to_node': ref['fine_to_node']}
    if set(values) != set(INPUT_KEYS):
        raise ValueError('Unexpected model inputs')
    return {k: v.to(device) for k, v in values.items()}


@torch.no_grad()
def coarse_pairs(base, output, source, reference, count):
    matcher = SuperPointMatching(count, base.coarse_matching.dual_normalization)
    q, r, scores = matcher(output['source_coarse'], output['reference_coarse'],
                          source['node_masks'].cuda(), reference['node_masks'].cuda())
    return {'source': q.cpu(), 'reference': r.cpu(), 'scores': scores.cpu()}


def patch_batch(source, reference, pairs, device='cuda'):
    q, r = pairs['source'], pairs['reference']
    return {name: value.to(device) for name, value in {
        'query_indices': source['knn_indices'][q], 'reference_indices': reference['knn_indices'][r],
        'query_points': source['knn_points'][q], 'reference_points': reference['knn_points'][r],
        'query_masks': source['knn_masks'][q], 'reference_masks': reference['knn_masks'][r]}.items()}


def matching_scores(base, output, patches):
    q = torch.cat([output['source_fine'], torch.zeros_like(output['source_fine'][:1])])
    r = torch.cat([output['reference_fine'], torch.zeros_like(output['reference_fine'][:1])])
    q = index_select(q, patches['query_indices'], dim=0)
    r = index_select(r, patches['reference_indices'], dim=0)
    logits = torch.einsum('bnd,bmd->bnm', q, r)/q.shape[-1]**.5
    return base.optimal_transport(logits, patches['query_masks'], patches['reference_masks'])


@torch.no_grad()
def prepare_observations(runner, row, cfg):
    query, reference = row['id'], row['reference']
    predicted = runner.predict(query, reference)
    current, target = runner.cloud(query), runner.cloud(reference)
    cdepth = runner.base.depth_coarse[0]
    context_ids = spatial_budget_indices(predicted['anc_points_coarse'].cpu().numpy(),
        min(cfg['coarse_nodes'], len(predicted['anc_points_coarse'])), seed=42, cell_m=1.)
    ref = cloud_view(runner, target, min(cfg['coarse_nodes'], len(target['features'])),
                     min(cfg['fine_points'], len(target['points'][runner.base.depth_fine])))
    baseline = {k: predicted[v].cpu() for k, v in {'estimated': 'estimated_transform',
        'source': 'anc_corr_points', 'reference': 'pos_corr_points', 'scores': 'corr_scores'}.items()}
    invariant_keys = ['anc_feats_coarse', 'pos_feats_coarse', 'anc_feats_fine', 'pos_feats_fine',
        'anc_points_fine', 'pos_points_fine', 'anc_node_corr_indices', 'pos_node_corr_indices',
        'matching_scores', 'anc_corr_points', 'pos_corr_points', 'corr_scores', 'estimated_transform']
    observations = {'id': query, 'reference_name': reference, 'baseline': baseline, 'reference': ref,
        'context': {'features': predicted['anc_feats_coarse'].cpu()[context_ids],
                    'points': predicted['anc_points_coarse'].cpu()[context_ids]},
        'original_current_branch_sha256': tensor_fingerprint({k: predicted[k] for k in invariant_keys}),
        'histories': []}
    labels = []
    truth = torch.tensor(row['truth_for_evaluation_only'], dtype=torch.float32, device='cuda')
    for slot, name in enumerate(row['history']):
        age = float(Path(query).stem)-float(Path(name).stem)
        if age <= 0:
            raise ValueError('Noncausal memory observation')
        paths = [p for p in row['relative_sha256'] if Path(p).name == Path(name).stem+'--'+Path(query).stem+'.json']
        if len(paths) != 1 or sha256_file(paths[0]) != row['relative_sha256'][paths[0]]:
            raise ValueError('Exact frozen predicted history transform required')
        relative = read(paths[0])
        if relative['history'] != name or relative['current'] != query:
            raise ValueError('Historical pair identity mismatch')
        cloud = runner.cloud(name)
        nc = min(cfg['coarse_nodes'], len(cloud['features']), len(current['features']))
        nf = min(cfg['fine_points'], len(cloud['points'][runner.base.depth_fine]), len(current['points'][runner.base.depth_fine]))
        item = {'name': name, 'age_seconds': age, 'slot': slot}
        item_labels = {}
        for mode, source_cloud, transform in [('memory', cloud, torch.tensor(relative['estimated'], dtype=torch.float32)),
                                             ('current-only', current, torch.eye(4))]:
            source = cloud_view(runner, source_cloud, nc, nf)
            h, r = runner.base.coarse_feat_refiner[0](source['coarse_points'].cuda()[None], ref['coarse_points'].cuda()[None],
                source['coarse_features'].cuda()[None], ref['coarse_features'].cuda()[None])
            coarse = {'source_coarse': torch.nn.functional.normalize(h, p=2, dim=1)[0],
                      'reference_coarse': torch.nn.functional.normalize(r, p=2, dim=1)[0]}
            pairs = coarse_pairs(runner.base, coarse, source, ref, cfg['coarse_pairs'])
            offset = int(hashlib.sha256((query+':'+str(slot)).encode()).hexdigest()[:8], 16)
            ids = np.sort(np.random.default_rng(42+offset).choice(len(pairs['source']), min(cfg['loss_pairs'], len(pairs['source'])), replace=False))
            fixed = {k: v[ids] for k, v in pairs.items()}
            # Label transform is desired CURRENT->map composed with predicted H->CURRENT.
            # It does not assume a GT historical relative transform at inference.
            label_transform = truth@transform.cuda()
            indices, overlaps = get_node_correspondences(source['coarse_points'].cuda(), ref['coarse_points'].cuda(),
                source['knn_points'].cuda(), ref['knn_points'].cuda(), invert_pose(label_transform), runner.base.matching_radius,
                ref_masks=source['node_masks'].cuda(), src_masks=ref['node_masks'].cuda(),
                ref_knn_masks=source['knn_masks'].cuda(), src_knn_masks=ref['knn_masks'].cuda())
            target = geometry_targets(source['coarse_points'].cuda(), ref['coarse_points'].cuda(), indices, overlaps)
            patches = patch_batch(source, ref, fixed)
            fine_target = fine_labels(*[patches[k] for k in ('query_points', 'reference_points', 'query_masks', 'reference_masks')],
                                      label_transform, runner.params.fine_loss.positive_radius)
            item[mode] = {'source': source, 'estimated_source_to_current': transform, 'fixed_loss_pairs': fixed}
            item_labels[mode] = {'fine': fine_target.cpu(), 'coarse': {k: v.cpu() for k, v in target.items()},
                'label_source_to_reference': label_transform.cpu(), 'coarse_indices': indices.cpu(), 'coarse_overlaps': overlaps.cpu()}
        observations['histories'].append(item)
        labels.append(item_labels)
    observations['baseline_evidence_sha256'] = tensor_fingerprint(baseline)
    return {'observations': observations, 'labels': labels}


def loss_for(base, model, stored, slot, mode, coarse_weight=.1):
    observations = stored['observations']
    history = observations['histories'][slot]
    output = model(**model_inputs(observations, history, mode))
    patches = patch_batch(history[mode]['source'], observations['reference'], history[mode]['fixed_loss_pairs'])
    scores = matching_scores(base, output, patches)
    fine = fine_loss(scores, stored['labels'][slot][mode]['fine'].cuda())
    target = {k: v.cuda() for k, v in stored['labels'][slot][mode]['coarse'].items()}
    coarse = fine.new_zeros(())
    if target['positive'].any():
        coarse = patch_geometry_loss({'anc_feats_coarse': output['source_coarse'],
            'pos_feats_coarse': output['reference_coarse']}, target)['loss']
    return {'loss': fine+coarse_weight*coarse, 'fine': fine, 'coarse': coarse}


@torch.no_grad()
def predict_history(base, model, observations, history, mode, coarse_count, *, enable_temporal=True):
    output = model(**model_inputs(observations, history, mode), diagnostics=True, enable_temporal=enable_temporal)
    source, reference = history[mode]['source'], observations['reference']
    pairs = coarse_pairs(base, output, source, reference, coarse_count)
    patches = patch_batch(source, reference, pairs)
    scores = matching_scores(base, output, patches)
    result = base.fine_matching(*[patches[k] for k in ('query_points', 'reference_points', 'query_masks', 'reference_masks')],
        scores if base.fine_matching.use_dustbin else scores[:, :-1, :-1], pairs['scores'].cuda())
    relative = history[mode]['estimated_source_to_current'].numpy().astype(np.float64)
    q = result[0].cpu().numpy().astype(np.float64)
    native_pose = invert_pose(result[3]).cpu().numpy().astype(np.float64)
    return {'id': 'history-'+str(history['slot']), 'source': q@relative[:3, :3].T+relative[:3, 3],
        'reference': result[1].cpu().numpy(), 'scores': result[2].cpu().numpy(),
        'estimated': native_pose@np.linalg.inv(relative), 'native_estimated': native_pose,
        'diagnostics': output['diagnostics'], 'coarse_pairs': len(pairs['source'])}
