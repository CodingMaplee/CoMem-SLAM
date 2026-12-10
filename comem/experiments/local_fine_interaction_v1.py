"""Observation-only patch interaction, before the original fine OT and LGR."""
import torch

from geotransformer.modules.ops import index_select
from comem.experiments.fine_memory import solve
from comem.training.balanced_fine_v1 import fine_terms


INPUT_KEYS = ('query_features', 'reference_features', 'query_masks', 'reference_masks')


def patch_inputs(sample, patch_ids=None, device='cuda'):
    def selected(name):
        value = sample[name]
        return (value if patch_ids is None else value[patch_ids]).to(device)
    qf, rf = [sample[k].to(device) for k in ('current_features', 'reference_features')]
    q = index_select(torch.cat((qf, torch.zeros_like(qf[:1]))), selected('query_indices'), dim=0)
    r = index_select(torch.cat((rf, torch.zeros_like(rf[:1]))), selected('reference_indices'), dim=0)
    return dict(query_features=q, reference_features=r, query_masks=selected('query_masks'),
                reference_masks=selected('reference_masks'))


def scores_for(base, model, sample, patch_ids=None, *, interaction=True, device='cuda'):
    inputs = patch_inputs(sample, patch_ids, device)
    q, r = model(**inputs, interaction=interaction)
    logits = torch.einsum('bnd,bmd->bnm', q, r) / q.shape[-1]**.5
    return base.optimal_transport(logits, inputs['query_masks'], inputs['reference_masks'])


def loss_terms(base, model, stored, *, interaction=True):
    sample = stored['observations']
    scores = scores_for(base, model, sample, sample['loss_patch_ids'], interaction=interaction)
    return fine_terms(scores, stored['loss_labels'].to(scores.device))


@torch.no_grad()
def predict(base, model, sample, *, interaction=True, chunk_size=32):
    """Chunk attention/OT only; use all original patches in ONE native LGR call."""
    count = len(sample['coarse_scores'])
    ids = torch.arange(count)
    scores = torch.cat([scores_for(base, model, sample, part, interaction=interaction)
                        for part in ids.split(chunk_size)], 0)
    return solve(base, sample, scores)
