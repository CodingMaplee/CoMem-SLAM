"""Short causal windows with explicit spatial/data provenance checks."""

import hashlib
import json
from pathlib import Path
from pathlib import PurePosixPath

import numpy as np
import torch
from torch.utils.data import Dataset


def audit_manifest(manifest):
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported sequence manifest schema')
    observations = manifest['observations']
    if manifest['max_history_gap_seconds'] <= 0 or manifest['minimum_split_separation_m'] <= 0:
        raise ValueError('Temporal and spatial separation limits must be positive')
    used = {'train': set(), 'validation': set()}
    seen_windows = set()
    for window in manifest['windows']:
        split = window['split']
        if split not in used or window['id'] in seen_windows:
            raise ValueError('Invalid split or duplicate window ID')
        seen_windows.add(window['id'])
        sequence = [*window['history'], window['query']]
        if len(sequence) < 2 or len(set(sequence)) != len(sequence):
            raise ValueError('Window needs distinct history and current observations')
        rows = [observations[name] for name in sequence]
        if len({row['run'] for row in rows}) != 1:
            raise ValueError('History cannot cross recording runs')
        times = [row['timestamp'] for row in rows]
        gaps = np.diff(times)
        if (not np.isfinite(times).all() or (gaps <= 0).any()
                or (gaps > manifest['max_history_gap_seconds']).any()):
            raise ValueError('History must be chronological and contiguous')
        reference = observations[window['reference']]
        if reference['role'] != 'aerial' or any(row['role'] != 'ground' for row in rows):
            raise ValueError('Expected a ground sequence and an aerial reference')
        all_rows = [*rows, reference]
        if any(row['split'] != split for row in all_rows):
            raise ValueError('History/reference crossed a split boundary')
        if len({row['forest'] for row in all_rows}) != 1:
            raise ValueError('A pair must belong to one forest')
        if any(row['forest'] not in ('Karawatha', 'Venman') for row in all_rows):
            raise ValueError('Small-sample training must not use held-out evaluation forests')
        used[split].update([*sequence, window['reference']])
    if not all(used.values()):
        raise ValueError('Both training and validation observations are required')
    if used['train'] & used['validation']:
        raise ValueError('Training and validation share observations')
    files = {}
    for split, identifiers in used.items():
        files[split] = set()
        for identifier in identifiers:
            file = PurePosixPath(observations[identifier]['file'])
            if file.is_absolute() or '..' in file.parts:
                raise ValueError('Observation file must stay inside processed_root')
            files[split].add(str(file))
    if files['train'] & files['validation']:
        raise ValueError('Training and validation share point-cloud files')
    positions = [np.asarray([observations[name]['position_xy'] for name in sorted(used[split])],
                            dtype=np.float64) for split in ('train', 'validation')]
    if any(array.ndim != 2 or array.shape[-1] != 2 or not np.isfinite(array).all()
           for array in positions):
        raise ValueError('Invalid observation positions')
    minimum = float(np.linalg.norm(positions[0][:, None] - positions[1][None], axis=-1).min())
    if minimum < manifest['minimum_split_separation_m']:
        raise ValueError('Training and validation geometry is too close')
    return {'train_observations': len(used['train']),
            'validation_observations': len(used['validation']),
            'shared_observations': 0, 'minimum_split_separation_m': minimum,
            'window_counts': {split: sum(w['split'] == split for w in manifest['windows'])
                              for split in used}}


class MemorySequenceDataset(Dataset):
    """Return feature-only history separately from the current pair's labels.

    Cached features/points are frozen observations. GT correspondence labels are
    supplied only to the loss, never to the recurrent writer or reader.
    """

    def __init__(self, manifest_path, cache_path, split):
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.audit = audit_manifest(self.manifest)
        self.cache = torch.load(cache_path, map_location='cpu', weights_only=True)
        digest = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
        if self.cache.get('manifest_sha256') != digest:
            raise ValueError('Feature cache belongs to a different manifest')
        if split not in ('train', 'validation'):
            raise ValueError('Use train or validation split')
        self.windows = [window for window in self.manifest['windows']
                        if window['split'] == split and window['id'] in self.cache['labels']]
        if not self.windows:
            raise ValueError(f'No usable {split} windows')
        for row in self.cache['observations'].values():
            if set(row) != {'features', 'points'}:
                raise ValueError('Observation cache may contain only features and points')
            features, points = row['features'], row['points']
            if (features.ndim != 2 or features.shape[-1] != 128 or len(features) == 0
                    or points.shape != (len(features), 3)
                    or not features.is_floating_point() or not points.is_floating_point()
                    or not torch.isfinite(features).all() or not torch.isfinite(points).all()):
                raise ValueError('Invalid cached observation geometry/features')
        for window in self.windows:
            labels = self.cache['labels'][window['id']]
            indices, overlaps = labels['indices'], labels['overlaps']
            if (indices.ndim != 2 or indices.shape[-1] != 2 or indices.dtype != torch.int64
                    or overlaps.shape != (len(indices),) or not torch.isfinite(overlaps).all()
                    or not len(indices) or (indices < 0).any()):
                raise ValueError('Invalid correspondence supervision')
            for dimension, name in enumerate(('query', 'reference')):
                if (indices[:, dimension] >= len(self.cache['observations'][window[name]]['features'])).any():
                    raise ValueError('Correspondence supervision is outside node bounds')

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        window = self.windows[index]
        observations = self.cache['observations']
        return {'id': window['id'],
                'history': [observations[name] for name in window['history']],
                'query': observations[window['query']],
                'reference': observations[window['reference']],
                'labels': self.cache['labels'][window['id']]}
