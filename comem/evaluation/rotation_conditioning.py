"""Offline point-to-point rotation diagnostics; no inference policy changes."""
import numpy as np


def rotation_information(points, weights):
    """Translation-eliminated Gauss-Newton rotation information, per unit mass.

    H = sum w (||x-c||^2 I - (x-c)(x-c)^T). This diagnoses the
    given point-to-point correspondences, not point-to-plane observability.
    """
    x, w = np.asarray(points, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    if x.shape != (len(w), 3) or not np.isfinite(x).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Finite points and nonnegative weights required')
    if not w.sum():
        return dict(eigenvalues=[0., 0., 0.], condition=None, center=[0., 0., 0.], rms_radius=0., effective_points=0.)
    w = w / w.sum()
    c = (x * w[:, None]).sum(0)
    a = x - c
    covariance = a.T @ (a * w[:, None])
    information = np.trace(covariance) * np.eye(3) - covariance
    eigenvalues = np.linalg.eigvalsh(information)
    return dict(eigenvalues=eigenvalues.tolist(), condition=float(eigenvalues[-1]/eigenvalues[0]) if eigenvalues[0]>1e-12 else None,
                center=c.tolist(), rms_radius=float(np.sqrt(np.trace(covariance))),
                effective_points=float(1/np.square(w).sum()))


def centered_torque(x, y, w, transform):
    """Gradient wrt left infinitesimal rotation after eliminating translation."""
    x,y,w,t = [np.asarray(v,dtype=np.float64) for v in (x,y,w,transform)]
    if not w.sum():
        return np.zeros(3)
    w = w/w.sum()
    a = x@t[:3,:3].T
    a -= (a*w[:,None]).sum(0)
    b = y-(y*w[:,None]).sum(0)
    return 2*np.sum(w[:,None]*np.cross(a,a-b),axis=0)


def unique_pairs(group):
    p = np.column_stack([group['source'], group['reference']]).astype(np.float64)
    pairs, inv = np.unique(p,axis=0,return_inverse=True)
    scores = np.zeros(len(pairs))
    np.maximum.at(scores,inv,group['scores'])
    return pairs,scores


def correspondence_change(old,new):
    a,wa = unique_pairs(old)
    b,wb = unique_pairs(new)
    joint = np.concatenate([a,b])
    _, inv = np.unique(joint,axis=0,return_inverse=True)
    ai,bi = inv[:len(a)],inv[len(a):]
    common = np.intersect1d(ai,bi)
    return dict(old_pairs=len(a),new_pairs=len(b),common_pairs=len(common),
                removed_pairs=len(a)-len(common),added_pairs=len(b)-len(common),
                jaccard=len(common)/(len(a)+len(b)-len(common)) if len(a)+len(b) else 1.)
