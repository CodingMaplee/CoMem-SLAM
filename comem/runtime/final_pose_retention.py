"""Score an immutable completed pose without changing correspondence evidence."""
import numpy as np

from comem.runtime.joint_correspondence_evidence import _unique


def append_scored_final_pose(result, current, histories, *, name, estimated,
                            history_mass=1., acceptance_radius=1.6):
    """Append a completed branch's pose; do not refine it or add evidence mass.

    The caller must actually compute the completed branch. This operation only
    compares its pose with already generated candidates under the receiving
    branch's original evidence/normalization/score. It is not a GT fallback or
    a guarantee that the chosen pose has smaller geometric error.
    """
    if history_mass < 0 or acceptance_radius <= 0:
        raise ValueError('Invalid evidence score configuration')
    pose = np.asarray(estimated, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Invalid completed pose')
    if any(c['id'] == name for c in result['candidates']):
        raise ValueError('Completed pose name must be unique')
    # Preserve the original disabled/no-usable-history behavior exactly.
    if not result['candidates'] or not histories or history_mass == 0:
        return result
    usable = [(g, _unique(g)) for g in histories]
    usable = [(g, e) for g, e in usable if e is not None and len(e[0]) >= 3]
    if not usable:
        return result
    chunks = []
    evidence = _unique(current)
    if evidence is not None:
        chunks.append(evidence)
    chunks += [(x, y, w * history_mass / len(usable)) for _, (x, y, w) in usable]
    x, y, w = [np.concatenate([c[i] for c in chunks]) for i in range(3)]
    distance = np.linalg.norm(x @ pose[:3, :3].T + pose[:3, 3] - y, axis=1)
    score = float(np.sum(w * np.maximum(1 - (distance / acceptance_radius) ** 2, 0) ** 2))
    candidates = [*result['candidates'], dict(id=name, estimated=pose.tolist(), consensus=score)]
    best = 0
    for index in range(1, len(candidates)):
        if candidates[index]['consensus'] > candidates[best]['consensus'] + 1e-12:
            best = index
    return {**result, 'candidates': candidates, 'selected': candidates[best]['id'],
            'estimated': np.asarray(candidates[best]['estimated'], dtype=np.float64).copy()}
