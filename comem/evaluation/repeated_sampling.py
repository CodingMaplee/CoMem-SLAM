"""Temporal block uncertainty for repeated samplings of identical queries."""

import numpy as np


def repeated_seed_block_interval(deltas, block_indices, *, replicates=20000, seed=20261019):
    """Return percentage-point interval without treating seeds as new queries.

    deltas[S,Q] is paired success difference for each seed and original query.
    First average seeds WITHIN each query; then resample whole temporal blocks.
    """
    deltas = np.asarray(deltas, dtype=float)
    blocks = np.asarray(block_indices)
    if (deltas.ndim != 2 or not all(deltas.shape) or not np.isfinite(deltas).all()
            or np.any(np.abs(deltas) > 1) or blocks.shape != (deltas.shape[1],)
            or not np.issubdtype(blocks.dtype, np.integer) or replicates < 1):
        raise ValueError('Finite [seeds,queries] deltas and integer block ID per query required')
    _, inverse, counts = np.unique(blocks, return_inverse=True, return_counts=True)
    gains = np.bincount(inverse, weights=deltas.mean(axis=0))
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(counts), size=(replicates, len(counts)))
    changes = gains[draw].sum(axis=1)/counts[draw].sum(axis=1)
    return {'original_queries': deltas.shape[1], 'seeds': deltas.shape[0], 'blocks': len(counts),
            'mean_gain_percentage_points': float(100*deltas.mean()),
            'temporal_block_bootstrap_95pct_gain_pp': (100*np.quantile(changes, [.025, .975])).tolist()}
