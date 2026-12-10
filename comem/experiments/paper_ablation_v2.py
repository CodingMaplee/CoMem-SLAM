"""Current-only fine calibration with no historical model inputs or pose hypotheses."""
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from comem.experiments import frame_evidence_v5 as f
from comem.experiments.absolute_support_v7 import frame_loss
from comem.experiments.temporal_geometry_v1 import correspondence_group
from comem.training.coarse import sha256_file


class CurrentStore:
    """Read SHA-sealed local training caches; expose only current/map evidence."""
    def __init__(self, parent):
        self.parent = Path(parent).resolve()
        self.cache = OrderedDict()
        self.verified = set()

    def load(self, path, digest, *, first_party_numpy=False):
        path = Path(path)
        if str(path) not in self.verified:
            assert sha256_file(path) == digest, str(path)
            self.verified.add(str(path))
        if first_party_numpy:
            assert path.resolve().is_relative_to(self.parent / 'samples')
        return torch.load(path, map_location='cpu', weights_only=not first_party_numpy)

    def get(self, record):
        identity = record['row']['id']
        if identity not in self.cache:
            if 'sample_file' in record:
                data = self.load(record['sample_file'], record['sample_sha256'], first_party_numpy=True)
                pack = data['observations']['packs'][0]
                current_nodes = data['observations']['nodes'][0]
                proposal, labels = data['proposals'][0], data['labels'][0]
            else:
                observed = self.load(record['current']['cache_file'], record['current']['cache_sha256'])['observations']
                metadata = self.load(record['metadata_file'], record['metadata_sha256'])
                pack, current_nodes = observed['current'], observed['nodes'][0]
                proposal, labels = metadata['proposals'][0], metadata['labels'][0]
            self.cache[identity] = current_only(pack, current_nodes, proposal, labels)
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(identity)
        return self.cache[identity]


def current_only(pack, current_nodes, proposal, labels=None):
    assert torch.equal(pack['relative'], torch.eye(4, dtype=pack['relative'].dtype))
    assert bool((current_nodes['observation'] == 0).all())
    assert bool((proposal['nodes']['observation'] == 0).all())
    original = {k: v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                for k, v in pack['original'].items()}
    return dict(pack=pack, proposal=proposal, labels=labels,
                observation=dict(nodes=[current_nodes], packs=[pack], groups=[original],
                                 retained=[], v1_pose=None))


def corrected(base, model, value, cfg):
    context = f.context_for(value['observation'], 0, 'within', cfg)
    assert bool(((context['observation'] == 0) | ~context['valid']).all())
    delta = f.corrections(model, value['proposal'], context, cfg['chunk_groups'])
    return f.updated_log(base, value['pack'], value['proposal'], delta), delta


def objective(base, model, value, truth, cfg):
    log, delta = corrected(base, model, value, cfg)
    calibration, preservation = f.calibration_loss(log, value['proposal'], value['labels'])
    absolute, detail = frame_loss(base, value['pack'], log, value['observation']['groups'], 0, [], truth)
    loss = calibration + cfg['joint_frame_weight'] * absolute + cfg['preservation_weight'] * preservation
    return dict(loss=loss, calibration=calibration, frame=absolute, preservation=preservation,
                mean_delta=delta.abs().mean(), gt_support=detail['gt_support'],
                absolute_eligible=detail['eligible'])


@torch.no_grad()
def infer(base, model, value, cfg):
    log, delta = corrected(base, model, value, cfg)
    group = correspondence_group(base, value['pack'], log)
    return dict(estimated=group['estimated'].tolist(), mean_abs_delta=float(delta.abs().mean()),
                accepted_pairs=len(group['scores']), no_history_inputs=True,
                no_history_hypotheses=True)
