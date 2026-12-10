"""Use causal temporal evidence to score references; always register the current cloud."""
from comem.models.temporal_hypothesis_selector_v1 import TemporalHypothesisSelectorV1


class HistoryReferenceSelectorV1(TemporalHypothesisSelectorV1):
    """Keep the previous temporal backbone and isolate reference-only supervision.

    The shared current token attends to real historical tokens in memory mode.
    Historical output actions and their fixed bias are not used in this task.
    """
    def forward(self, beta, spectral, spatial, distance, ages, *, mode='memory'):
        out=super().forward(beta,spectral,spatial,distance,ages,mode=mode)
        return {k:out[k][:,0] for k in ('scores','base_scores','delta')}
