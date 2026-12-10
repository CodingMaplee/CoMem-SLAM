"""Observation-only adapter to the existing frozen neural correspondence solver."""

import torch

from dataset.dataset_utils import create_batch
from misc.torch_utils import to_device


@torch.no_grad()
def predict_cached_pair(base, params, source, target):
    """Source->target from points/features only; no poses, priors or GT labels."""
    device = next(base.parameters()).device

    def observation(cloud):
        batch = to_device(create_batch([cloud['input_points']], params.model_params.quantizer, params),
                          device, construct_octree_neigh=True)
        scale = None if cloud['shift_and_scale'] is None else cloud['shift_and_scale'].to(device)
        return batch, scale, to_device(cloud['local'], device)

    sb, ss, sf = observation(source); tb, ts, tf = observation(target)
    prediction = base.predict_pair({'anc_batch': sb, 'pos_batch': tb,
        'anc_shift_and_scale': ss, 'pos_shift_and_scale': ts,
        'anc_local_feats': sf, 'pos_local_feats': tf})[0]
    arrays = {name: prediction[key].detach().cpu().numpy() for name,key in (
        ('estimated', 'estimated_transform'), ('source_corr', 'anc_corr_points'),
        ('target_corr', 'pos_corr_points'), ('scores', 'corr_scores'),
        ('source_node_indices', 'anc_node_corr_indices'), ('target_node_indices', 'pos_node_corr_indices'))}
    return arrays
