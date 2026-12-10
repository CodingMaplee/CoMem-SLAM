"""Device-neutral extraction from existing frozen GeoTransformer samples.

Only hard-coded allocation devices in upstream OT/LGR are replaced in subclasses;
the protected upstream classes and running GPU benchmark are never modified.
"""

import numpy as np
import torch
from torch import nn

from comem.experiments.geotransformer_memory import model_inputs, patch_batch
from geotransformer.modules.geotransformer import SuperPointMatching
from geotransformer.modules.sinkhorn import LearnableLogOptimalTransport
from models.layers.local_global_registration import LocalGlobalRegistration


class DeviceProcrustes(nn.Module):
    def forward(self, src, ref, weights):
        squeeze = src.ndim == 2
        if squeeze:
            src, ref, weights = src[None], ref[None], weights[None]
        weights = weights/((weights.sum(1, keepdim=True))+1e-5)
        weights = weights[..., None]
        xc, yc = (src*weights).sum(1, keepdim=True), (ref*weights).sum(1, keepdim=True)
        covariance = (src-xc).transpose(1, 2)@(weights*(ref-yc))
        u, _, v = torch.svd(covariance.cpu())
        u, v = u.to(src.device), v.to(src.device)
        correction = torch.eye(3, device=src.device, dtype=src.dtype)[None].repeat(len(src), 1, 1)
        correction[:, -1, -1] = torch.sign(torch.linalg.det(v@u.transpose(1, 2)))
        rotation = v@correction@u.transpose(1, 2)
        translation = yc.transpose(1, 2)-rotation@xc.transpose(1, 2)
        transform = torch.eye(4, device=src.device, dtype=src.dtype)[None].repeat(len(src), 1, 1)
        transform[:, :3, :3], transform[:, :3, 3:] = rotation, translation
        return transform[0] if squeeze else transform


class DeviceLocalGlobalRegistration(LocalGlobalRegistration):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.use_dustbin:
            raise ValueError('V2 device port supports the frozen no-dustbin LGR only')
        self.procrustes = DeviceProcrustes()

    def compute_correspondence_matrix(self, scores, query_masks, reference_masks):
        qtop, qids = scores.topk(self.k, dim=2)
        rtop, rids = scores.topk(self.k, dim=1)
        qm, rm = torch.zeros_like(scores), torch.zeros_like(scores)
        qm.scatter_(2, qids, qtop)
        rm.scatter_(1, rids, rtop)
        a, b = qm > self.confidence_threshold, rm > self.confidence_threshold
        selected = a&b if self.mutual else a|b
        return selected&query_masks[:, :, None]&reference_masks[:, None, :]

    @staticmethod
    def convert_to_batch(x, y, scores, chunks):
        width = max(b-a for a, b in chunks)
        q, r = x.new_zeros((len(chunks), width, 3)), y.new_zeros((len(chunks), width, 3))
        w = scores.new_zeros((len(chunks), width))
        for i, (a, b) in enumerate(chunks):
            q[i, :b-a], r[i, :b-a], w[i, :b-a] = x[a:b], y[a:b], scores[a:b]
        return q, r, w


class DeviceLogOptimalTransport(LearnableLogOptimalTransport):
    def forward(self, scores, row_masks=None, col_masks=None):
        batch, nr, nc = scores.shape
        if row_masks is None or col_masks is None:
            raise ValueError('Frozen patch masks required')
        row_pad = torch.cat([~row_masks, torch.zeros((batch, 1), dtype=torch.bool, device=scores.device)], 1)
        col_pad = torch.cat([~col_masks, torch.zeros((batch, 1), dtype=torch.bool, device=scores.device)], 1)
        padded = torch.cat([torch.cat([scores, self.alpha.expand(batch, nr, 1)], -1),
                            self.alpha.expand(batch, 1, nc+1)], 1)
        padded = padded.masked_fill(row_pad[:, :, None]|col_pad[:, None, :], -self.inf)
        rv, cv = row_masks.float().sum(1), col_masks.float().sum(1)
        norm = -(rv+cv).log()
        mu = torch.cat([norm[:, None].expand(-1, nr), (cv.log()+norm)[:, None]], 1).masked_fill(row_pad, -self.inf)
        nu = torch.cat([norm[:, None].expand(-1, nc), (rv.log()+norm)[:, None]], 1).masked_fill(col_pad, -self.inf)
        return self.log_sinkhorn_normalization(padded, mu, nu)-norm[:, None, None]


def deduplicate_group(group):
    if not len(group['scores']):
        return group
    pairs = torch.cat([group['source'], group['reference']], -1).numpy()
    _, inverse = np.unique(pairs, axis=0, return_inverse=True)
    # Max original score, stable first tie: same representative as inference fusion.
    scores = group['scores'].numpy()
    order = np.lexsort((np.arange(len(scores)), -scores, inverse))
    selected = order[np.r_[True, inverse[order][1:] != inverse[order][:-1]]]
    return {k: v[selected] if k in ('source', 'reference', 'scores', 'source_features', 'reference_features', 'ambiguity')
            else v for k, v in group.items()}


@torch.no_grad()
def extract_history(base, model, observed, history, coarse_count=64):
    output = model(**model_inputs(observed, history, 'memory', device='cpu'))
    source, reference = history['memory']['source'], observed['reference']
    matcher = SuperPointMatching(coarse_count, base.coarse_matching.dual_normalization)
    qi, ri, coarse_scores = matcher(output['source_coarse'], output['reference_coarse'],
                                    source['node_masks'], reference['node_masks'])
    pairs = {'source': qi, 'reference': ri, 'scores': coarse_scores}
    patches = patch_batch(source, reference, pairs, device='cpu')
    # Gather the same padded fine descriptors used in the original matching_scores.
    q = torch.cat([output['source_fine'], torch.zeros_like(output['source_fine'][:1])])
    r = torch.cat([output['reference_fine'], torch.zeros_like(output['reference_fine'][:1])])
    qf, rf = q[patches['query_indices']], r[patches['reference_indices']]
    logits = torch.einsum('bnd,bmd->bnm', qf, rf)/qf.shape[-1]**.5
    log_scores = base.optimal_transport(logits, patches['query_masks'], patches['reference_masks'])
    probability = log_scores[:, :-1, :-1].exp()
    corr = base.fine_matching.compute_correspondence_matrix(probability, patches['query_masks'], patches['reference_masks'])
    result = base.fine_matching(*[patches[k] for k in ('query_points', 'reference_points', 'query_masks', 'reference_masks')],
                                log_scores[:, :-1, :-1], coarse_scores)
    b, a, c = corr.nonzero(as_tuple=True)
    if not torch.equal(result[0], patches['query_points'][b, a]) or not torch.equal(result[1], patches['reference_points'][b, c]):
        raise ValueError('Correspondence feature identities differ from original LGR ordering')
    rel = history['memory']['estimated_source_to_current'].double()
    native = torch.linalg.inv(result[3].double())
    score = probability[b, a, c]
    ambiguity = torch.stack([score/probability.sum(-1)[b, a].clamp_min(1e-8),
                             score/probability.sum(-2)[b, c].clamp_min(1e-8)], -1)
    group = {'id': 'history-'+str(history['slot']),
             'source': result[0].double()@rel[:3, :3].T+rel[:3, 3], 'reference': result[1].double(),
             'scores': result[2].double(), 'estimated': native@torch.linalg.inv(rel),
             'source_features': qf[b, a].float(), 'reference_features': rf[b, c].float(),
             'ambiguity': ambiguity.float(), 'age_seconds': history['age_seconds']}
    return deduplicate_group(group)


def attach_confidences(model, groups):
    logits, result = [], []
    for g in groups:
        value = model(g['source_features'], g['reference_features'], g['scores'].float(),
                      g['ambiguity'], g['age_seconds'])
        logits.append(value)
        result.append({**g, 'confidence': value.sigmoid().double()})
    return result, logits
