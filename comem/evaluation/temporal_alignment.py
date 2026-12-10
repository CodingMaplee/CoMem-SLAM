"""Explicit transform directions for point-cloud-only temporal controls."""

import numpy as np


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
            or np.linalg.norm(matrix[:3,:3].T @ matrix[:3,:3]-np.eye(3)) > 1e-4
            or np.linalg.det(matrix[:3,:3]) < 0):
        raise ValueError('Expected a finite rigid transform with positive rotation determinant')
    return matrix


def current_pose_from_history(history_to_map, history_to_current):
    """Map<-Current = (Map<-History) (Current<-History)^-1; estimates only."""
    return rigid_matrix(history_to_map) @ np.linalg.inv(rigid_matrix(history_to_current))


def pose_errors(estimated, truth):
    """Offline evaluation; preserve the pinned baseline trace-angle convention."""
    estimated, truth = rigid_matrix(estimated), rigid_matrix(truth)
    rte = float(np.linalg.norm(estimated[:3,3]-truth[:3,3]))
    rre = float(np.degrees(np.arccos(np.clip((np.trace(truth[:3,:3].T@estimated[:3,:3])-1)/2,-1,1))))
    return {'rte': rte, 'rre': rre, 'success': bool(rte < 2 and rre < 5)}


def correspondence_residuals(source, target, source_to_target):
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError('Expected aligned source/target [N,3] arrays')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite correspondence')
    t = rigid_matrix(source_to_target)
    return np.linalg.norm(source @ t[:3,:3].T + t[:3,3]-target, axis=1)
