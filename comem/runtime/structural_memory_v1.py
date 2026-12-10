"""Bounded, provenance-aware spatial groups; no labels or map poses are accepted."""
from dataclasses import dataclass
import numpy as np
from comem.runtime.geometry_budget import spatial_budget_indices


@dataclass
class StructureSlots:
    points: np.ndarray
    members: np.ndarray
    mask: np.ndarray
    metadata: np.ndarray
    observations: tuple


class StructuralMemory:
    """Incremental voxel grouping in one fixed local anchor, not semantic tracking."""
    def __init__(self, cell_m, capacity):
        if cell_m <= 0 or capacity <= 0:
            raise ValueError('Positive cell size and capacity required')
        self.cell_m, self.capacity = float(cell_m), int(capacity)
        self.seen, self.cells = set(), {}

    def write(self, observation_id, points, features, to_anchor, age):
        if observation_id in self.seen:
            return False
        if age <= 0:
            raise ValueError('Only past observations may be written')
        x, f, t = np.asarray(points), np.asarray(features), np.asarray(to_anchor)
        if x.shape != (len(f), 3) or t.shape != (4, 4) or not all(np.isfinite(v).all() for v in (x,f,t)):
            raise ValueError('Invalid observation geometry/features')
        x = x@t[:3,:3].T+t[:3,3]
        cells, inverse = np.unique(np.floor(x/self.cell_m).astype(np.int64), axis=0, return_inverse=True)
        for i, key in enumerate(map(tuple, cells)):
            ids = inverse == i
            self.cells.setdefault(key, {})[observation_id] = (x[ids].mean(0), f[ids].mean(0), float(age))
        self.seen.add(observation_id)
        if len(self.cells) > self.capacity:
            keys = sorted(self.cells)
            centers = np.array([np.mean([v[0] for v in self.cells[k].values()],0) for k in keys])
            keep = spatial_budget_indices(centers, self.capacity, seed=42, cell_m=self.cell_m)
            self.cells = {keys[i]:self.cells[keys[i]] for i in keep}
        return True

    def read(self, anchor_to_current):
        if not self.cells:
            raise ValueError('Empty memory has no structural slots')
        keys = sorted(self.cells); names = tuple(sorted(self.seen)); width = len(names)
        dim = next(iter(self.cells[keys[0]].values()))[1].shape[-1]
        members = np.zeros((len(keys),width,dim),np.float32)
        masks = np.zeros((len(keys),width),bool)
        meta = np.zeros((len(keys),width,5),np.float32)
        centers = []
        for i,k in enumerate(keys):
            values = self.cells[k]
            center = np.mean([v[0] for v in values.values()],0); centers.append(center)
            mean_f = np.mean([v[1] for v in values.values()],0)
            for j,name in enumerate(names):
                if name not in values:continue
                x,f,age = values[name]
                members[i,j], masks[i,j] = f, True
                cosine = np.dot(f,mean_f)/(np.linalg.norm(f)*np.linalg.norm(mean_f)+1e-8)
                # Dispersion describes a tentative voxel group, not pose covariance.
                meta[i,j] = [np.log1p(age),np.linalg.norm(x-center)/self.cell_m,cosine,np.log1p(len(values)),1.]
        t = np.asarray(anchor_to_current)
        centers = np.asarray(centers)@t[:3,:3].T+t[:3,3]
        return StructureSlots(centers.astype(np.float32),members,masks,meta,names)


def structure_from_history(histories, level, capacity, cell_m):
    ordered = sorted(histories,key=lambda h:-h['age_seconds'])
    if not ordered:return None
    anchor = ordered[0]['memory']['estimated_source_to_current'].numpy().astype(float)
    memory = StructuralMemory(cell_m,capacity)
    for h in ordered:
        source = h['memory']['source']; relative = h['memory']['estimated_source_to_current'].numpy().astype(float)
        memory.write(h['name'],source[level+'_points'].numpy(),source[level+'_features'].numpy(),
                     np.linalg.inv(anchor)@relative,h['age_seconds'])
    return memory.read(anchor)
