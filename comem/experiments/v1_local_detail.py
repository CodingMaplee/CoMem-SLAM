"""Observation-only binding for intact V1 history matching and fixed supervision."""
from functools import partial

from comem.experiments.geotransformer_memory import model_inputs, loss_for, predict_history


def context(observed, history, device='cuda'):
    own = history['memory']['source']
    current = history['current-only']['source']
    return {k: v.to(device) for k, v in dict(
        source_fine_points=own['fine_points'], current_fine_points=current['fine_points'],
        current_fine_features=current['fine_features']).items()}


class BoundDetail:
    def __init__(self, model, observed, device='cuda'):
        self.model, self.observed, self.device = model, observed, device

    def for_history(self, history):
        return partial(self.model, **context(self.observed, history, self.device))


def loss(base, model, stored, slot, coarse_weight):
    observed = stored['observations']
    history = observed['histories'][slot]
    bound = BoundDetail(model, observed).for_history(history)
    # Exactly the original V1 fine OT NLL + original coarse term. The coarse
    # term is constant here because V1 and all its coarse outputs stay frozen.
    return loss_for(base, bound, stored, slot, 'memory', coarse_weight)


def predict(base, model, observed, history, count):
    return predict_history(base, BoundDetail(model, observed).for_history(history),
                           observed, history, 'memory', count)
