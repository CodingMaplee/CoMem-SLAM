"""Observation-only packing and optional coarse-feature injection for the pilot."""

import numpy as np
import torch

from comem.runtime.geometry_budget import spatial_budget_indices
from comem.evaluation.temporal_alignment import rigid_matrix


INPUT_KEYS = ('query_features', 'query_points', 'history_features', 'history_points', 'history_ages')


def pack_observations(query, histories, max_nodes=128):
    """No labels enter packing. Both arms receive identical history-token counts."""
    qf, qp = query['features'], query['points']
    if qf.ndim != 2 or qp.shape != (len(qf), 3) or max_nodes <= 0:
        raise ValueError('Current decoded features, coordinates and positive token cap required')
    pooled = {mode: {'features': [], 'points': [], 'ages': []} for mode in ('memory', 'current-only')}
    for history in histories:
        age = float(history['age_seconds'])
        if not np.isfinite(age) or age <= 0:
            raise ValueError('Only causal historical observations may be packed')
        hf, hp = history['features'], history['points']
        if hf.ndim != 2 or hf.shape[-1] != qf.shape[-1] or hp.shape != (len(hf), 3):
            raise ValueError('Historical features/coordinates differ')
        count = min(max_nodes, len(qf), len(hf))
        if not count:
            continue
        hidx = spatial_budget_indices(hp.numpy(), count, seed=42, cell_m=1.)
        qidx = spatial_budget_indices(qp.numpy(), count, seed=42, cell_m=1.)
        transform = torch.as_tensor(rigid_matrix(history['estimated_history_to_current']), dtype=qp.dtype)
        aligned = hp[hidx]@transform[:3, :3].T+transform[:3, 3]
        for mode, features, points in [('memory', hf[hidx], aligned), ('current-only', qf[qidx], qp[qidx])]:
            pooled[mode]['features'].append(features)
            pooled[mode]['points'].append(points)
            pooled[mode]['ages'].append(torch.full((count,), age, dtype=qf.dtype))
    output = {}
    for mode, values in pooled.items():
        output[mode] = {
            'query_features': qf.unsqueeze(0), 'query_points': qp.unsqueeze(0),
            'history_features': (torch.cat(values['features']) if values['features'] else qf.new_empty((0, qf.shape[-1]))).unsqueeze(0),
            'history_points': (torch.cat(values['points']) if values['points'] else qp.new_empty((0, 3))).unsqueeze(0),
            'history_ages': (torch.cat(values['ages']) if values['ages'] else qf.new_empty(0)).unsqueeze(0)}
    return output


def model_inputs(packed, mode, device='cuda'):
    """Explicit whitelist keeps offline supervision outside the model call."""
    return {name: packed[mode][name].to(device) for name in INPUT_KEYS}


@torch.no_grad()
def predict_pair(runner, model, packed, query, reference, mode='memory'):
    """Reuse the original point/fine-feature path, replacing only coarse features."""
    source, target = runner.cloud(query), runner.cloud(reference)
    sb, ss, sf = runner.observation(source)
    rb, rs, rf = runner.observation(target)
    enhanced, diagnostic = model(**model_inputs(packed, mode), return_diagnostics=True)
    original = source['features'].to(enhanced.device)
    if enhanced.shape != (1, *original.shape):
        raise ValueError('Memory changed the number of current nodes')

    def replace(features):
        if not torch.allclose(features, original, atol=1e-6, rtol=1e-5):
            raise ValueError('Cached features and original decoder output differ')
        return enhanced[0]

    pair = {'anc_batch': sb, 'pos_batch': rb, 'anc_shift_and_scale': ss, 'pos_shift_and_scale': rs,
            'anc_local_feats': sf, 'pos_local_feats': rf}
    prediction = runner.base.predict_pair(pair, query_coarse_transform=replace)[0]
    return prediction, diagnostic
