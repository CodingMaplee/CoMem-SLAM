"""Frozen V1 fine proposals, relational contexts, and differentiable logit updates."""
import numpy as np
import torch
from torch.nn import functional as F

from comem.evaluation.temporal_correspondence_geometry import correspondence_indices
from comem.experiments.geotransformer_memory import model_inputs, coarse_pairs, patch_batch, matching_scores
from comem.training.aligned_proposals import observed_loss_pairs
from comem.training.fine_memory import fine_labels
from misc.poses import invert_pose


def nodes(source, reference, scores, observation):
    x, y, w = [torch.as_tensor(v).float().cpu().clone() for v in (source, reference, scores)]
    if len(w):
        a = (x - x.mean(0)).norm(dim=-1) / 20
        b = (y - y.mean(0)).norm(dim=-1) / 20
        features = torch.stack((w.clamp_min(1e-6).log() / 4, a, b, (a - b).abs()), -1)
    else:
        features = torch.empty((0, 4))
    return dict(source=x, reference=y, scores=w, features=features,
                observation=torch.full((len(w),), observation, dtype=torch.long), valid=torch.ones(len(w), dtype=torch.bool))


def select(nodes_, count, seed=42):
    return correspondence_indices(*[nodes_[k].numpy() for k in ('source','reference','scores')], count, seed)


def relation_context(groups, target, mode, budget=256, own_count=128, seed=42):
    if mode not in ('within', 'cross', 'repeat-current'):
        raise ValueError('Unknown relation context')
    selected = []
    if mode == 'within':
        selected = [(target, int(i)) for i in select(groups[target], budget, seed)]
    else:
        selected = [(target, int(i)) for i in select(groups[target], own_count, seed)]
        other = [0] if mode == 'repeat-current' else [i for i in range(len(groups)) if i != target and len(groups[i]['source'])]
        if other:
            remaining = budget - own_count
            for index, g in enumerate(other):
                quota = remaining // len(other) + (index < remaining % len(other))
                if quota:
                    selected += [(g, int(i)) for i in select(groups[g], quota, seed)]
    # Cross-view copies of the same point pair must not gain attention mass.
    if selected:
        x = torch.stack([groups[g]['source'][i] for g, i in selected]).numpy()
        y = torch.stack([groups[g]['reference'][i] for g, i in selected]).numpy()
        w = torch.stack([groups[g]['scores'][i] for g, i in selected]).numpy()
        keep = correspondence_indices(x, y, w, budget, seed)
        selected = [selected[int(i)] for i in keep]
    template = groups[target]
    result = {k: torch.stack([groups[g][k][i] for g, i in selected]) if selected else template[k][:0].clone() for k in template}
    lookup = torch.tensor(selected, dtype=torch.long).reshape(-1, 2)
    # Pad to equal tensor/attention budgets; padded nodes never add evidence.
    pad = budget - len(selected)
    for key, value in result.items():
        fill = torch.zeros((pad, *value.shape[1:]), dtype=value.dtype)
        if key == 'observation': fill.fill_(-1)
        result[key] = torch.cat((value, fill))
    lookup = torch.cat((lookup, torch.full((pad, 2), -1, dtype=torch.long)))
    return result, lookup


def device_nodes(value):
    return {k: v.cuda() for k, v in value.items()}


def correspondence_group(base, packed, log_scores):
    p = {k: v.cuda() for k, v in packed['patches'].items()}
    result = base.fine_matching(*[p[k] for k in ('query_points','reference_points','query_masks','reference_masks')],
        log_scores[:, :-1, :-1], packed['coarse_scores'].cuda())
    relative = packed['relative'].numpy().astype(np.float64)
    native = invert_pose(result[3]).cpu().numpy().astype(np.float64)
    return dict(id=packed['id'],source=result[0].cpu().numpy().astype(np.float64) @ relative[:3,:3].T + relative[:3,3],
        reference=result[1].cpu().numpy(),scores=result[2].cpu().numpy(),estimated=native @ np.linalg.inv(relative))


@torch.no_grad()
def pack_history(base, v1, obs, history, cfg, coarse_count):
    output = v1(**model_inputs(obs, history, 'memory'))
    source, reference = history['memory']['source'], obs['reference']
    pairs = coarse_pairs(base, output, source, reference, coarse_count)
    patches = patch_batch(source, reference, pairs)
    log_scores = matching_scores(base, output, patches)
    # Rebuild the exact original pre-OT dot-product logits.
    q = torch.cat((output['source_fine'], torch.zeros_like(output['source_fine'][:1])))
    r = torch.cat((output['reference_fine'], torch.zeros_like(output['reference_fine'][:1])))
    raw = torch.einsum('bnd,bmd->bnm', q[patches['query_indices']], r[patches['reference_indices']]) / q.shape[-1] ** .5
    replay = base.optimal_transport(raw, patches['query_masks'], patches['reference_masks'])
    assert torch.equal(replay, log_scores), 'Cached pre-OT logits do not reproduce the exact original matching matrix'
    probability = log_scores[:, :-1, :-1].exp()
    mask = base.fine_matching.compute_correspondence_matrix(probability, patches['query_masks'], patches['reference_masks'])
    cells = torch.nonzero(mask, as_tuple=False)
    batch, qi, ri = cells.unbind(1)
    xs, ys = patches['query_points'][batch,qi], patches['reference_points'][batch,ri]
    weights = probability[batch,qi,ri]
    choose = correspondence_indices(xs.cpu().numpy(), ys.cpu().numpy(), weights.cpu().numpy(), cfg['target_nodes_per_history'])
    chosen = cells[torch.as_tensor(choose, device='cuda')]
    batch, qi, ri = chosen.unbind(1)
    relative = history['memory']['estimated_source_to_current']
    aligned = patches['query_points'][batch,qi].cpu() @ relative[:3,:3].T + relative[:3,3]
    nd = nodes(aligned, patches['reference_points'][batch,ri].cpu(), probability[batch,qi,ri].cpu(), history['slot']+1)
    # Update every alias of a selected physical fine-point pair in all patches.
    nref = len(reference['fine_points']) + 1
    allkeys = (patches['query_indices'][:,:,None] * nref + patches['reference_indices'][:,None,:]).cpu().numpy()
    chosen_keys = allkeys[batch.cpu().numpy(), qi.cpu().numpy(), ri.cpu().numpy()]
    sorter = np.argsort(chosen_keys)
    positions = np.searchsorted(chosen_keys[sorter], allkeys.reshape(-1))
    eligible = positions < len(chosen_keys)
    flat = np.flatnonzero(eligible)
    flat = flat[chosen_keys[sorter[positions[flat]]] == allkeys.reshape(-1)[flat]] if len(chosen_keys) else flat[:0]
    valid_mask = (patches['query_masks'][:,:,None] & patches['reference_masks'][:,None,:]).cpu().numpy().reshape(-1)
    flat = flat[valid_mask[flat]]
    assignment = sorter[positions[flat]] if len(flat) else np.empty(0, dtype=np.int64)
    # Exactly the corrected observation-only16-region index rule.
    sampled = observed_loss_pairs(pairs, obs['id'], history['slot'], cfg['loss_pairs'])
    fullpairs = list(zip(pairs['source'].tolist(), pairs['reference'].tolist()))
    loss_ids = torch.tensor([fullpairs.index(v) for v in zip(sampled['source'].tolist(), sampled['reference'].tolist())])
    packed = dict(id='history-'+str(history['slot']),nodes=nd,relative=relative.cpu(),raw_logits=raw.cpu(),
        patches={k:v.cpu() for k,v in patches.items()},coarse_scores=pairs['scores'],loss_ids=loss_ids,
        update_cells=torch.from_numpy(flat.astype(np.int64)),update_nodes=torch.from_numpy(assignment.astype(np.int64)))
    group = correspondence_group(base, packed, log_scores)
    return packed, group


def revised_logits(packed, delta, subset=None):
    raw = packed['raw_logits'].cuda()
    flat = raw.reshape(-1)
    updated = flat.index_add(0, packed['update_cells'].cuda(), delta[packed['update_nodes'].cuda()]).reshape_as(raw)
    if subset is not None:
        updated = updated[subset.cuda()]
    return updated


def context_residuals(labels, lookup):
    result = torch.full((len(lookup),), float('inf'))
    for group in range(len(labels)):
        mask = lookup[:,0] == group
        result[mask] = labels[group][lookup[mask,1]]
    return result


def quality_loss(logits, residuals, valid, high=.5, bad=1.6):
    positive = (residuals < high) & valid
    negative = (residuals > bad) & valid
    terms = []
    if positive.any(): terms.append(F.softplus(-logits[positive]).mean())
    if negative.any(): terms.append(F.softplus(logits[negative]).mean())
    return torch.stack(terms).mean() if terms else logits.sum()*0


def relation_loss(base, model, sample, slot, mode, cfg):
    packed = sample['histories'][slot]; query = packed['nodes']; target = slot+1
    context, lookup = relation_context(sample['nodes'], target, mode, cfg['context_nodes'], cfg['cross_own_context_nodes'], cfg['seed'])
    result = model(device_nodes(query), device_nodes(context))
    subset = packed['loss_ids']; patches = packed['patches']
    logits = revised_logits(packed,result['delta'],subset)
    scores = base.optimal_transport(logits,patches['query_masks'][subset].cuda(),patches['reference_masks'][subset].cuda())
    fine = -scores[sample['fine_labels'][slot].cuda()].mean()
    qr = sample['residuals'][target].cuda(); cr = context_residuals(sample['residuals'],lookup).cuda()
    qvalid = query['valid'].cuda(); cvalid = context['valid'].cuda()
    node = quality_loss(result['quality_logits'],qr,qvalid,cfg['high_quality_radius_m'],cfg['bad_quality_radius_m'])
    positive = (qr[:,None]<cfg['high_quality_radius_m']) & (cr[None]<cfg['high_quality_radius_m'])
    negative = (qr[:,None]>cfg['bad_quality_radius_m']) | (cr[None]>cfg['bad_quality_radius_m'])
    valid = result['pair_valid'] & qvalid[:,None] & cvalid[None]
    targets = torch.full_like(result['pair_logits'],cfg['bad_quality_radius_m'])
    targets[positive] = 0
    targets[negative] = cfg['bad_quality_radius_m'] + 1
    pair = quality_loss(result['pair_logits'],targets,valid,cfg['high_quality_radius_m'],cfg['bad_quality_radius_m'])
    loss = fine + cfg['node_loss_weight']*node + cfg['pair_loss_weight']*pair
    return dict(loss=loss,fine=fine,node=node,pair=pair,mean_delta=result['delta'].mean(),
                positive_nodes=int((qr<cfg['high_quality_radius_m']).sum()),
                positive_pairs=int((positive&valid).sum()))
