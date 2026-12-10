"""Observed full-patch competitors and task-aligned, physical-pair supervision.

Proposals are fixed without labels. Labels/calibration tensors live separately
from the observation-only model dictionaries. No GT pose enters inference.
"""
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from comem.experiments.temporal_geometry_v1 import nodes, relation_context, device_nodes, correspondence_group
from comem.experiments.current_competition_v1 import centered_competitors
from comem.runtime.geometry_budget import spatial_budget_indices
from comem.runtime.joint_correspondence_evidence import _unique
from comem.evaluation.temporal_alignment import pose_errors


def proposals(packed, log, observation, source_groups=1024, candidates=4, seed=42):
    """Top alternatives across ALL patches; exact physical aliases updated once.

    Keeping each patch row's topK before physical dedup retains the global topK
    distinct references (apart from deterministic equal-score tie choices).
    """
    p = packed['patches']; x = p['query_points'].numpy(); y = p['reference_points'].numpy()
    sx, si = np.unique(x.reshape(-1, 3), axis=0, return_inverse=True)
    ry, ri = np.unique(y.reshape(-1, 3), axis=0, return_inverse=True)
    si = si.reshape(x.shape[:2]); ri = ri.reshape(y.shape[:2]); nr = len(ry)
    probability = log[:, :-1, :-1].exp().cpu().numpy()
    valid = (p['query_masks'][:, :, None]&p['reference_masks'][:, None, :]).numpy()
    order = np.argsort(-np.where(valid, probability, -1), axis=-1, kind='stable')[:, :, :candidates]
    b, q, _ = np.indices(order.shape); r = order
    keep = valid[b, q, r]; b, q, r = b[keep], q[keep], r[keep]
    flat = (b*x.shape[1]+q)*y.shape[1]+r
    key = si[b, q]*nr+ri[b, r]; score = probability[b, q, r]
    if not len(key): raise ValueError('No valid observed fine-point proposals')
    sort = np.lexsort((flat, -score, key))
    take = sort[np.r_[True, np.diff(key[sort]) != 0]]
    flat, key, score = flat[take], key[take], score[take]
    sort = np.lexsort((key % nr, -score, key//nr)); flat, key, score = flat[sort], key[sort], score[sort]
    starts = np.r_[0, np.flatnonzero(np.diff(key//nr))+1]
    ranks = np.arange(len(key))-np.repeat(starts, np.diff(np.r_[starts, len(key)]))
    sources = key[starts]//nr
    sources = sources[spatial_budget_indices(sx[sources], min(source_groups, len(sources)), seed=seed)]
    take = (ranks < candidates)&np.isin(key//nr, sources)
    flat, key, score = flat[take], key[take], score[take]
    _, groups = np.unique(key//nr, return_inverse=True)
    allkey = si[:, :, None]*nr+ri[:, None, :]
    sort = np.argsort(key); at = np.searchsorted(key[sort], allkey.reshape(-1))
    cells = np.flatnonzero((at < len(key))&valid.reshape(-1))
    cells = cells[key[sort[at[cells]]] == allkey.reshape(-1)[cells]]
    assignment = sort[at[cells]]
    relative = packed['relative'].numpy().astype(np.float64)
    aligned = sx[key//nr].astype(np.float64)@relative[:3, :3].T+relative[:3, 3]
    nd = nodes(aligned, ry[key % nr], score, observation)
    first = np.r_[0, np.flatnonzero(np.diff(groups))+1]
    # One representative per physical reference too, picked by observed score.
    rs = np.lexsort((flat, -score, key % nr)); col = rs[np.r_[True, np.diff((key % nr)[rs]) != 0]]
    def decode(ff):
        return torch.from_numpy(ff//(x.shape[1]*y.shape[1])), torch.from_numpy((ff//y.shape[1]) % x.shape[1]), torch.from_numpy(ff % y.shape[1])
    rb, rq, _ = decode(flat[first]); cb, _, cr = decode(flat[col])
    return dict(nodes=nd, groups=torch.from_numpy(groups), update_cells=torch.from_numpy(cells.astype(np.int32)),
        update_nodes=torch.from_numpy(assignment.astype(np.int32)), row_batch=rb, row_index=rq, col_batch=cb, col_index=cr,
        native_pair_keys=torch.from_numpy(key), nr=nr)


def residuals(source, reference, transform):
    t = np.asarray(transform)
    return np.linalg.norm(source@t[:3, :3].T+t[:3, 3]-reference, axis=-1)


def calibration_labels(packed, cp, initial_log, truth, sigma=.5, radius=1.6):
    """Labels only AFTER proposals. Full row/column incl. dustbin, no fake match."""
    p = packed['patches']; rel = packed['relative'].numpy().astype(np.float64)
    x = p['query_points'].numpy().astype(np.float64)@rel[:3, :3].T+rel[:3, 3]
    y = p['reference_points'].numpy().astype(np.float64)
    t = np.asarray(truth); mapped = x@t[:3, :3].T+t[:3, 3]
    rb, rq = cp['row_batch'].numpy(), cp['row_index'].numpy()
    cb, cr = cp['col_batch'].numpy(), cp['col_index'].numpy()
    rd = np.linalg.norm(mapped[rb, rq, None]-y[rb], axis=-1)
    cd = np.linalg.norm(mapped[cb]-y[cb, cr, None], axis=-1)
    out = {}
    for name, dist, valid, teacher in [('row', rd, p['reference_masks'].numpy()[rb], initial_log[cp['row_batch'], cp['row_index']]),
            ('col', cd, p['query_masks'].numpy()[cb], initial_log[cp['col_batch'], :, cp['col_index']])]:
        weight = np.exp(-.5*(dist/sigma)**2)*valid*(dist < radius)
        total = weight.sum(-1); target = np.zeros((len(dist), dist.shape[1]+1), np.float32)
        matched = total > 0; target[matched, :-1] = weight[matched]/total[matched, None]; target[~matched, -1] = 1
        arg = teacher.argmax(-1).numpy(); good = arg < dist.shape[1]
        good[good] &= dist[np.flatnonzero(good), arg[good]] < .5
        out[name] = dict(target=torch.from_numpy(target), teacher=teacher.softmax(-1).cpu(), preserve=torch.from_numpy(good),
            matched=int(matched.sum()), reject=int((~matched).sum()),
            gray_nearest=int(((np.where(valid, dist, np.inf).min(-1) >= .5)&matched).sum()))
    return out


def calibration_loss(log, cp, label):
    zero = log.sum()*0; absolute = []; preservation = []
    for name, value in [('row', log[cp['row_batch'].to(log.device), cp['row_index'].to(log.device)]),
                        ('col', log[cp['col_batch'].to(log.device), :, cp['col_index'].to(log.device)])]:
        q = label[name]['target'].to(log.device); keep = label[name]['preserve'].to(log.device)
        absolute.append(-(q*value).sum(-1).mean())
        if keep.any():
            teacher = label[name]['teacher'].to(log.device)[keep]
            preservation.append(F.kl_div(F.log_softmax(value[keep], -1), teacher, reduction='batchmean'))
    return torch.stack(absolute).mean(), torch.stack(preservation).mean() if preservation else zero


def corrections(model, cp, context, chunk_groups=128):
    """Chunk complete source groups, preserving pre-tanh physical centering."""
    q = device_nodes(cp['nodes']); c = device_nodes(context); groups = cp['groups'].cuda()
    pieces = []
    for start in range(0, int(groups.max())+1, chunk_groups):
        mask = (groups >= start)&(groups < start+chunk_groups)
        part = {k: v[mask] for k, v in q.items()}
        # Inputs are observations; parameters provide gradients under non-reentrant checkpoint.
        if torch.is_grad_enabled():
            # Capture dictionaries by value: backward recomputation must not use next chunk.
            def forward_chunk(part_=part, context_=c): return model(part_, context_)['delta']
            pieces.append(checkpoint(forward_chunk, use_reentrant=False))
        else: pieces.append(model(part, c)['delta'])
    return centered_competitors(torch.cat(pieces), groups)


def updated_log(base, packed, cp, delta):
    raw = packed['raw_logits'].cuda(); flat = raw.reshape(-1)
    flat = flat.index_add(0, cp['update_cells'].long().cuda(), delta[cp['update_nodes'].long().cuda()])
    return base.optimal_transport(flat.reshape_as(raw), packed['patches']['query_masks'].cuda(), packed['patches']['reference_masks'].cuda())


def kernel(x, y, poses, radius):
    return np.stack([np.maximum(1-(residuals(x, y, t)/radius)**2, 0)**2 for t in poses])


def evidence_weights(base, packed, log):
    """Exactly accepted LGR physical pairs, max alias probability, unit mass."""
    with torch.no_grad():
        p = packed['patches']; mask = base.fine_matching.compute_correspondence_matrix(log[:, :-1, :-1].exp(),
            p['query_masks'].cuda(), p['reference_masks'].cuda())
        b, q, r = torch.nonzero(mask, as_tuple=True)
        x, y = p['query_points'][b.cpu(), q.cpu()].numpy(), p['reference_points'][b.cpu(), r.cpu()].numpy()
        pair, inverse = np.unique(np.c_[x, y], axis=0, return_inverse=True)
        rel = packed['relative'].numpy().astype(np.float64)
        aligned = pair[:, :3].astype(np.float64)@rel[:3, :3].T+rel[:3, 3]
    prob = log[b, q, r].exp()
    if base.fine_matching.use_global_score: prob = prob*packed['coarse_scores'].cuda()[b]
    values = prob.new_zeros(len(pair)).scatter_reduce(0, torch.tensor(inverse, device=log.device), prob, reduce='amax', include_self=True)
    return aligned, pair[:, 3:], values/values.sum().clamp_min(1e-12)


def frame_loss(base, packed, log, original_groups, target, pose_pool, truth, radius=1.6, temperature=.02):
    x, y, w = evidence_weights(base, packed, log)
    poses = [np.asarray(t) for t in pose_pool]+[np.asarray(truth)]
    errors = [pose_errors(t, truth) for t in pose_pool]
    good = [e['rte'] < 1 and e['rre'] < 2 for e in errors]+[True]
    bad = [i for i, g in enumerate(good) if not g]
    zero = log.sum()*0
    support = sum(int((residuals(g['source'], g['reference'], truth) < radius).sum()) for g in original_groups)
    if not bad or len(w) < 3 or support < 3:
        return zero, dict(bad=len(bad), active_pairs=len(w), geometric_support=support)
    usable = [i for i, g in enumerate(original_groups[1:], 1) if (e := _unique(g)) is not None and len(e[0]) >= 3]
    if target > 0 and target not in usable:
        return zero, dict(bad=len(bad), active_pairs=len(w), unusable_history=True)
    fixed = np.zeros(len(poses)); mass = 1 if target == 0 else 1/len(usable)
    for i, g in enumerate(original_groups):
        if i == target or (i > 0 and i not in usable): continue
        e = _unique(g)
        if e is not None:
            xx, yy, ww = e
            fixed += kernel(xx, yy, poses, radius)@ww*(1 if i == 0 else 1/len(usable))
    values = torch.tensor(kernel(x, y, poses, radius), device=log.device, dtype=w.dtype)@w*mass
    values = values+torch.tensor(fixed, device=log.device, dtype=w.dtype)
    positive = values[torch.tensor(good, device=log.device)].max(); negative = values[bad].max()
    return F.softplus((negative-positive)/temperature), dict(bad=len(bad), active_pairs=len(w),
        positive=float(positive.detach()), negative=float(negative.detach()))


def context_for(obs, target, mode, cfg):
    return relation_context(obs['nodes'], target, mode, cfg['context_nodes'], cfg['cross_own_context_nodes'], cfg['seed'])[0]
