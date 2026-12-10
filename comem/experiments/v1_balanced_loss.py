"""Alternative fine OT objective for the unchanged historical GeoTransformer V1."""

from comem.experiments.geotransformer_memory import model_inputs, patch_batch, matching_scores
from comem.training.balanced_fine_v1 import fine_terms
from comem.training.geometry_supervision import patch_geometry_loss


def loss_terms(base, model, stored, slot, mode):
    observations = stored['observations']
    history = observations['histories'][slot]
    output = model(**model_inputs(observations, history, mode))
    patches = patch_batch(history[mode]['source'], observations['reference'], history[mode]['fixed_loss_pairs'])
    scores = matching_scores(base, output, patches)
    labels = stored['labels'][slot][mode]
    terms = fine_terms(scores, labels['fine'].cuda())
    target = {key: value.cuda() for key, value in labels['coarse'].items()}
    coarse = scores.new_zeros(())
    if target['positive'].any():
        coarse = patch_geometry_loss({'anc_feats_coarse': output['source_coarse'],
            'pos_feats_coarse': output['reference_coarse']}, target)['loss']
    return {**terms, 'coarse': coarse}


def objective(terms, balanced, scale, coarse_weight):
    if scale <= 0 or coarse_weight < 0:
        raise ValueError('Positive fine scale and nonnegative coarse weight required')
    return scale * terms['balanced'] + coarse_weight * terms['coarse'] if balanced else (
        terms['original'] + coarse_weight * terms['coarse'])


def validation_rank(summary):
    return (summary['new_severe'], -summary['success'], -summary['strict'],
            summary['mean_rte_original_success'], summary['mean_rre_original_success'])
