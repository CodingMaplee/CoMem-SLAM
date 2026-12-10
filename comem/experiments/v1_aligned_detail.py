"""Train the same local-detail module on frozen V1's actual proposal regions."""
from comem.experiments.geotransformer_memory import model_inputs, coarse_pairs, patch_batch, matching_scores
from comem.experiments.v1_local_detail import context
from comem.training.aligned_proposals import observed_loss_pairs
from comem.training.balanced_fine_v1 import fine_terms
from comem.training.fine_memory import fine_labels
from comem.training.geometry_supervision import patch_geometry_loss


def aligned_detail_loss(base, model, stored, slot, *, proposal_count=64, loss_count=16, coarse_weight=.1,
                        positive_radius=1.6):
    obs = stored['observations']; h = obs['histories'][slot]
    output = model(**context(obs, h), **model_inputs(obs, h, 'memory'))
    # coarse_pairs is no-grad, sees only frozen observation-derived features.
    actual = coarse_pairs(base, output, h['memory']['source'], obs['reference'], proposal_count)
    sampled = observed_loss_pairs(actual, obs['id'], slot, loss_count)
    patches = patch_batch(h['memory']['source'], obs['reference'], sampled)
    # Labels are generated ONLY after the observation-only proposal draw.
    target = stored['labels'][slot]['memory']
    labels = fine_labels(*[patches[k] for k in ('query_points', 'reference_points', 'query_masks', 'reference_masks')],
                         target['label_source_to_reference'].cuda(), positive_radius)
    terms = fine_terms(matching_scores(base, output, patches), labels)
    geometry = {k: v.cuda() for k, v in target['coarse'].items()}
    coarse = terms['original'].new_zeros(())
    if geometry['positive'].any():
        coarse = patch_geometry_loss({'anc_feats_coarse': output['source_coarse'],
                                     'pos_feats_coarse': output['reference_coarse']}, geometry)['loss']
    return dict(loss=terms['original'] + coarse_weight * coarse, fine=terms['original'], coarse=coarse,
                positive=terms['positive'], unmatched=terms['unmatched'],
                positive_count=terms['positive_count'], unmatched_count=terms['unmatched_count'],
                pairs=sampled, actual_pairs=actual)
