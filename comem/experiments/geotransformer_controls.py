"""Observation-only coarse/fine exchanges and original LGR hypothesis capture."""

import numpy as np
import torch

from comem.experiments.geotransformer_memory import matching_scores, patch_batch
from geotransformer.modules.ops import apply_transform
from misc.poses import invert_pose


@torch.no_grad()
def match_with_donors(base, observations, history, mode, pairs, fine_output, *, capture_local=False):
    source, reference = history[mode]['source'], observations['reference']
    patches = patch_batch(source, reference, pairs)
    scores = matching_scores(base, fine_output, patches)
    solver = base.fine_matching
    captured = []

    def capture(module, args, output):
        if args[0].ndim == 3:
            captured.append(output.detach().clone())

    hook = solver.procrustes.register_forward_hook(capture) if capture_local else None
    try:
        result = solver(*[patches[k] for k in ('query_points', 'reference_points', 'query_masks', 'reference_masks')],
                        scores if solver.use_dustbin else scores[:, :-1, :-1], pairs['scores'].cuda())
    finally:
        if hook is not None:
            hook.remove()
    relative = history[mode]['estimated_source_to_current'].numpy().astype(np.float64)
    q = result[0].cpu().numpy().astype(np.float64)
    native = invert_pose(result[3]).cpu().numpy().astype(np.float64)
    group = {'id': 'history-'+str(history['slot']), 'source': q@relative[:3, :3].T+relative[:3, 3],
             'reference': result[1].cpu().numpy(), 'scores': result[2].cpu().numpy(),
             'estimated': native@np.linalg.inv(relative)}
    local = {'poses': np.empty((0, 4, 4)), 'votes': np.empty(0, dtype=np.int64)}
    if captured:
        if len(captured) != 1:
            raise ValueError('Unexpected original LGR local hypothesis batches')
        x, y = result[0], result[1]
        if solver.correspondence_limit is not None and len(result[2]) > solver.correspondence_limit:
            ids = result[2].topk(solver.correspondence_limit, largest=True).indices
            x, y = x[ids], y[ids]
        votes = (torch.linalg.vector_norm(x[None]-apply_transform(y[None], captured[0]), dim=-1)
                 < solver.acceptance_radius).sum(-1).cpu().numpy()
        local = {'poses': np.linalg.inv(captured[0].cpu().numpy().astype(np.float64))@np.linalg.inv(relative),
                 'votes': votes}
    return group, local


def retained_local_hypotheses(histories, local, per_history):
    """Original inlier-vote ordering only, stable ties; no truth or quality filtering.

    Budget is a maximum. If the original LGR generates fewer hypotheses, record
    that deficit rather than adding synthetic poses or duplicated padding.
    """
    if per_history < 0:
        raise ValueError('Negative hypothesis budget')
    result = []
    for history, item in zip(histories, local):
        poses, votes = item['poses'], item['votes']
        if len(poses) != len(votes) or not np.isfinite(poses).all():
            raise ValueError('Invalid local hypothesis capture')
        order = np.argsort(-votes, kind='stable')[:per_history]
        for rank, index in enumerate(order):
            result.append((f'retained-local-history-{history["slot"]}-rank-{rank}', poses[index]))
    return result
