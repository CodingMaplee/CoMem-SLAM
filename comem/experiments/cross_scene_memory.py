"""Frozen forest validation on an additional scene, separate from Samford outputs."""

from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch

from comem.evaluation.candidates import FrozenCloudCache
from comem.evaluation.temporal_alignment import rigid_matrix
from comem.experiments.samford import REPO, SamfordRunner
from comem.training.coarse import load_frozen_base
from misc.torch_utils import set_seed


def compose_current_pose(history_to_reference, history_to_current):
    """x_ref = T_history_ref @ inverse(T_history_current) @ x_current."""
    hr = rigid_matrix(history_to_reference)
    hc = rigid_matrix(history_to_current)
    return hr@np.linalg.inv(hc)


def failure_stratum(baseline_success, has_support, history_certificate):
    if baseline_success:
        return 'baseline-success'
    return ('supported-' if has_support else 'unsupported-')+('history-recoverable' if history_certificate else 'no-history-certificate')


class FrozenForestRunner:
    # Reuse exactly the frozen original-current point/fine-feature prediction path.
    observation = SamfordRunner.observation
    predict = SamfordRunner.predict

    def __init__(self, index, cache_root):
        set_seed(42)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.dataset = Path(index['dataset_root'])
        self.base, self.params, self.provenance = load_frozen_base(REPO)
        if self.provenance != index['provenance']:
            raise ValueError('Existing scene cache belongs to another frozen backbone')
        if self.params.gravity_align or self.params.remove_height_offset or self.params.local.icp_eval:
            raise ValueError('GT preprocessing / ICP is outside this protocol')
        if self.base.fine_matching.num_refinement_steps != 5:
            raise ValueError('Original five-step solver required')
        torch.det(torch.eye(3, device='cuda')).item()
        self.cache = FrozenCloudCache(self.base, self.params, cache_root, self.provenance)
        self.loaded = OrderedDict()

    def cloud(self, name):
        if not self.cache.path(str(self.dataset), name).exists():
            raise ValueError('Required immutable scene encoding is missing: '+name)
        if name not in self.loaded:
            self.loaded[name] = self.cache.encode(str(self.dataset), name)
            if len(self.loaded) > 24:
                self.loaded.popitem(last=False)
        else:
            self.loaded.move_to_end(name)
        return self.loaded[name]
