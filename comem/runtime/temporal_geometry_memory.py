"""Deterministic current-preserving geometry memory, without pose labels or learned gates."""

import numpy as np

from comem.evaluation.temporal_alignment import rigid_matrix


def _keys(xyz, voxel):
    return np.floor(xyz/voxel).astype(np.int64)


def _records(keys):
    return np.ascontiguousarray(keys).view(np.dtype((np.void, keys.dtype.itemsize*3))).reshape(-1)


def build_geometry_memory(current_points, histories, voxel=.4, radius=30.):
    """Histories: dicts with points, estimated_history_to_current and age_seconds.

    Current points are unchanged. Newest historical observation fills vacant
    current-frame voxels first; older observations only fill remaining cells.
    No truth transforms, map matching results or success labels are consumed.
    """
    current=np.asarray(current_points,dtype=np.float64)
    if current.ndim!=2 or current.shape[1]!=3 or not len(current) or not np.isfinite(current).all():
        raise ValueError('Expected nonempty finite current [N,3] points')
    if not np.isfinite(voxel) or voxel<=0 or not np.isfinite(radius) or radius<=0:
        raise ValueError('Positive finite spatial settings required')
    occupied=np.unique(_records(_keys(current,voxel)))
    values=[current.copy()];origins=[np.full(len(current),-1,dtype=np.int16)];statistics=[]
    observations=sorted(histories,key=lambda h:h['age_seconds'])
    for h in observations:
        age=float(h['age_seconds']);points=np.asarray(h['points'],dtype=np.float64)
        if not np.isfinite(age) or age<=0 or points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError('Expected causal finite historical observations')
        t=rigid_matrix(h['estimated_history_to_current'])
        aligned=points@t[:3,:3].T+t[:3,3]
        aligned=aligned[np.linalg.norm(aligned[:,:2],axis=1)<=radius]
        if len(aligned):
            keys=_keys(aligned,voxel)
            unique,inverse,counts=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
            centroids=np.stack([np.bincount(inverse,weights=aligned[:,d]) for d in range(3)],axis=1)/counts[:,None]
            missing=~np.isin(_records(unique),occupied)
            addition=centroids[missing]
            occupied=np.unique(np.concatenate([occupied,_records(unique[missing])]))
        else:addition=np.empty((0,3),dtype=np.float64)
        index=int(h['history_index'])
        values.append(addition);origins.append(np.full(len(addition),index,dtype=np.int16))
        statistics.append({'history_index':index,'age_seconds':age,'within_radius_points':len(aligned),'added_points':len(addition)})
    return {'points':np.concatenate(values),'origin':np.concatenate(origins),
            'statistics':statistics,'current_points':len(current),'total_points':sum(len(v) for v in values)}
