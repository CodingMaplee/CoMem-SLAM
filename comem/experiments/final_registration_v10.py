"""Frozen observation-only inference for the final added fine head.

Truth, registration success and candidate labels are deliberately absent from
the inference interfaces. Final V1 is a retained pose, never a truth fallback.
"""
import numpy as np
import torch

from comem.experiments import frame_evidence_v5 as f
from comem.experiments.geotransformer_memory import cloud_view, predict_history
from comem.experiments.temporal_geometry_v1 import nodes, pack_history, correspondence_group
from comem.evaluation.temporal_correspondence_geometry import correspondence_indices
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.runtime.hypothesis_preserving_fusion import fuse_with_retained_hypotheses
from comem.runtime.final_pose_retention import append_scored_final_pose


@torch.no_grad()
def capture_current(runner, query, reference):
    saved = {}
    a = runner.base.optimal_transport.register_forward_pre_hook(
        lambda m, args: saved.update(ot=[v.detach().cpu().clone() for v in args]))
    b = runner.base.fine_matching.register_forward_pre_hook(
        lambda m, args: saved.update(fine=[v.detach().cpu().clone() for v in args]))
    try:
        output = runner.predict(query, reference)
    finally:
        a.remove(); b.remove()
    raw, _, _ = saved['ot']
    x, y, xm, ym, _, coarse = saved['fine']
    group = {k: output[v].cpu().clone() for k, v in dict(
        source='anc_corr_points', reference='pos_corr_points', scores='corr_scores',
        estimated='estimated_transform').items()}
    packed = dict(raw_logits=raw, patches=dict(query_points=x, reference_points=y,
        query_masks=xm, reference_masks=ym), coarse_scores=coarse, original=group,
        relative=torch.eye(4), id='original-current')
    return packed, output


@torch.no_grad()
def observed_views(runner, identity, reference, history_names, relative, current, output, budget):
    # relative is a dictionary of predicted transforms only, not pose metadata.
    cur, ref = runner.cloud(identity), runner.cloud(reference)
    ids = spatial_budget_indices(output['anc_points_coarse'].cpu().numpy(),
        min(budget['coarse_nodes'], len(output['anc_points_coarse'])), seed=42, cell_m=1.)
    observation = dict(id=identity, reference_name=reference, baseline=current,
        reference=cloud_view(runner, ref, min(budget['coarse_nodes'], len(ref['features'])),
            min(budget['fine_points'], len(ref['points'][runner.base.depth_fine]))),
        context=dict(features=output['anc_feats_coarse'].cpu()[ids], points=output['anc_points_coarse'].cpu()[ids]), histories=[])
    for slot, name in enumerate(history_names):
        age = float(identity.rsplit('/', 1)[-1][:-4])-float(name.rsplit('/', 1)[-1][:-4])
        if runner.urban:
            age *= 1e-9
        assert age > 0, 'Noncausal history'
        h = runner.cloud(name)
        nc = min(budget['coarse_nodes'], len(h['features']), len(cur['features']))
        nf = min(budget['fine_points'], len(h['points'][runner.base.depth_fine]), len(cur['points'][runner.base.depth_fine]))
        observation['histories'].append(dict(name=name, slot=slot, age_seconds=age,
            memory=dict(source=cloud_view(runner, h, nc, nf), estimated_source_to_current=torch.tensor(relative[name], dtype=torch.float32))))
    return observation


def solve(observation, groups, solver, keep_v1=True):
    result = fuse_with_retained_hypotheses(groups[0], groups[1:], observation['retained'], **solver)
    if keep_v1 and observation['v1_pose'] is not None:
        result = append_scored_final_pose(result, groups[0], groups[1:], name='complete-frozen-v1',
            estimated=observation['v1_pose'], history_mass=solver['history_mass'], acceptance_radius=solver['acceptance_radius'])
    return result


@torch.no_grad()
def pack_observations(base, v1, untrained, observed, current, relation_cfg, cfg, coarse_count, solver):
    ids = correspondence_indices(*[current['original'][k].numpy() for k in ('source', 'reference', 'scores')], 512)
    obs = dict(nodes=[nodes(*[current['original'][k][ids] for k in ('source', 'reference', 'scores')], 0)],
        packs=[current], groups=[{k: v.numpy() for k, v in current['original'].items()}], retained=[], v1_pose=None)
    for history in observed['histories']:
        original = predict_history(base, untrained, observed, history, 'memory', coarse_count)
        obs['retained'].append(('retained-untrained-'+original['id'], original['estimated']))
        pack, group = pack_history(base, v1, observed, history, relation_cfg, coarse_count)
        obs['packs'].append(pack); obs['groups'].append(group); obs['nodes'].append(pack['nodes'])
    v1_result = solve(obs, obs['groups'], solver, keep_v1=False)
    obs['v1_pose'] = v1_result['estimated'].tolist()
    proposals = []
    for target, pack in enumerate(obs['packs']):
        log = base.optimal_transport(pack['raw_logits'].cuda(), pack['patches']['query_masks'].cuda(), pack['patches']['reference_masks'].cuda())
        proposals.append(f.proposals(pack, log, target, cfg['source_groups'], cfg['candidates_per_source'], cfg['seed']))
    return obs, proposals, v1_result


@torch.no_grad()
def infer(base, model, observation, proposals, cfg, solver):
    if len(observation['groups']) == 1:
        return solve(observation, observation['groups'], solver)
    groups = []
    for target, packed in enumerate(observation['packs']):
        context = f.context_for(observation, target, 'within', cfg)
        delta = f.corrections(model, proposals[target], context, cfg['chunk_groups'])
        log = f.updated_log(base, packed, proposals[target], delta)
        group = correspondence_group(base, packed, log)
        if bool((delta == 0).all()):
            for key in ('source', 'reference', 'scores', 'estimated'):
                assert np.array_equal(group[key], observation['groups'][target][key]), (target, key)
        groups.append(group)
    return solve(observation, groups, solver)


def replace_lowest_pairs(pairs, insertions, full_scores):
    """Diagnostic-only, fixed count, no duplicate coarse pairs; inputs untouched."""
    q, r, scores = [pairs[k].clone() for k in ('source', 'reference', 'scores')]
    existing = set(zip(q.tolist(), r.tolist()))
    missing = sorted(set(tuple(v) for v in insertions)-existing)
    if len(missing) > len(q):
        raise ValueError('Oracle insertions exceed the fixed pair budget')
    available = [int(i) for i in np.argsort(scores.numpy(), kind='stable')
        if (int(q[i]), int(r[i])) not in set(tuple(v) for v in insertions)]
    if len(available) < len(missing):
        raise ValueError('Insufficient non-oracle rows to replace')
    for index, (a, b) in zip(available, missing):
        q[index], r[index], scores[index] = a, b, full_scores[a, b]
    assert len(set(zip(q.tolist(), r.tolist()))) == len(q)
    return dict(source=q, reference=r, scores=scores), len(missing)
