"""Natural registration labels stay outside the ranker and its feature inputs."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from comem.training.coarse import sha256_file


def success_ranking_loss(scores, success_mask):
    """Cross entropy of the best valid reference against all invalid references.

    Every valid reference is eligible to be the selected positive; other valid
    references are never negatives. Unlike summing many positive probabilities,
    a per-query loss below log(2) guarantees a positive Top-1 (absent a tie).
    All-positive pools have no contrast. All-negative pools have no valid target.
    """
    if (scores.ndim != 1 or success_mask.shape != scores.shape or not scores.numel()
            or success_mask.dtype != torch.bool or scores.device != success_mask.device
            or not torch.isfinite(scores).all()):
        raise ValueError('Expected finite candidate scores and an aligned boolean success mask')
    if not success_mask.any():
        raise ValueError('An all-failure pool has no positive ranking target')
    if success_mask.all():
        return scores.sum() * 0.
    best_positive = scores[success_mask].max()
    return F.softplus(torch.logsumexp(scores[~success_mask], dim=0) - best_positive)


def informative(row):
    mask = row['registration_success_mask']
    return any(mask) and not all(mask)


def training_batches(rows, seed, updates, accumulate):
    rng = np.random.default_rng(seed)
    order, result = [], []
    for _ in range(updates):
        batch = []
        for _ in range(accumulate):
            if not order:
                order = rng.permutation(len(rows)).tolist()
            batch.append(rows[order.pop()]['id'])
        result.append(batch)
    return result


def load_natural_success_package(path):
    """Check source lineage and all 2,080 pair labels before any neural training."""
    path = Path(path)
    package = json.loads(path.read_text())
    if package['new_training_started'] or set(package['splits']) != {'train','validation'}:
        raise ValueError('Expected the prepared independent train/validation package')
    identities = {s:set() for s in package['splits']}
    provenance = package['encoding_provenance']
    for condition, src in package['sources'].items():
        if src['width_degrees'] is not None:
            raise ValueError('Controlled or synthetic observations are excluded from this experiment')
        for key, field in [('manifest','manifest_sha256'),('ranking_report','ranking_sha256'),
                           ('registration_report','registration_sha256'),('supervision_report','supervision_sha256')]:
            if sha256_file(src[key]) != src[field]:
                raise ValueError('Natural package source changed: '+key)
        manifest = json.loads(Path(src['manifest']).read_text())
        ranking = json.loads(Path(src['ranking_report']).read_text())
        registration = json.loads(Path(src['registration_report']).read_text())
        if (ranking['status'] != 'passed' or registration['status'] != 'passed'
                or ranking['provenance'] != provenance
                or registration['lineage']['ranking_sha256'] != src['ranking_sha256']):
            raise ValueError('Incomplete, stale or incompatible frozen registration source')
        pairs = {(p['id'],p['candidate_position']):p for p in registration['pairs']}
        for name, observation in manifest['observations'].items():
            identities[observation['split']].add(name)
        for split, rows in package['splits'].items():
            for row in (r for r in rows if r['condition'] == condition):
                if row['synthetic_partial_view'] or row.get('augmentation') or row['split'] != split:
                    raise ValueError('A natural training query has an incompatible condition or split')
                source_id = row['id'].split('::',1)[1]
                mask = row['registration_success_mask']
                if not (len(mask) == len(row['reference_cache']) == len(row['msgv_scores']) == 20):
                    raise ValueError('Misaligned natural candidate pool')
                for j, ok in enumerate(mask):
                    pair = pairs[(source_id,j)]
                    ref = manifest['gallery'][split][row['candidate_indices'][j]]
                    if (pair['query_file'] != row['query'] or pair['reference_file'] != ref
                            or pair['success'] != ok
                            or (pair['rte'] < 2 and pair['rre'] < 5) != ok
                            or abs(pair['rte']-row['registration_rte'][j]) > 1e-9
                            or abs(pair['rre']-row['registration_rre'][j]) > 1e-9):
                        raise ValueError('Pair evidence / candidate / success-mask disagreement')
                if informative(row) != row['ranking_supervision_eligible']:
                    raise ValueError('Informative training pool flag changed')
    if identities['train'] & identities['validation']:
        raise ValueError('Natural source file crosses the train/validation boundary')
    ids = [r['id'] for rows in package['splits'].values() for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate packaged query IDs')
    return package


def registration_metrics(rows, scores):
    """Replay the actual immutable selected-pair result for every query, including easy pools."""
    if len(rows) != len(scores) or not rows:
        raise ValueError('Scores must cover the complete nonempty query split')
    details = []
    for row, values in zip(rows, scores):
        values = np.asarray(values, dtype=float)
        if values.shape != (20,) or not np.isfinite(values).all():
            raise ValueError('Invalid candidate scores')
        selected = int(values.argmax())
        baseline = int(np.argmax(row['msgv_scores']))
        mask = row['registration_success_mask']
        rte, rre = row['registration_rte'][selected], row['registration_rre'][selected]
        if not np.isfinite([rte,rre]).all():
            raise ValueError('Invalid immutable pair errors')
        details.append({'id':row['id'],'condition':row['condition'],
            'selected_position':selected,'baseline_position':baseline,'success':mask[selected],
            'baseline_success':mask[baseline], 'rte':rte,'rre':rre,
            'strict_success':bool(rte < 1 and rre < 2), 'scores':values.tolist()})
    summary = {'queries':len(rows),'success_count':sum(r['success'] for r in details),
        'success_rate':sum(r['success'] for r in details)/len(rows),
        'strict_success_count_1m_2deg':sum(r['strict_success'] for r in details),
        'oracle_success_count':sum(any(r['registration_success_mask']) for r in rows),
        'informative_pools':sum(informative(r) for r in rows),
        'all_success_pools':sum(all(r['registration_success_mask']) for r in rows),
        'all_failure_pools':sum(not any(r['registration_success_mask']) for r in rows),
        'candidate_changes':sum(r['selected_position'] != r['baseline_position'] for r in details),
        'recovered_ids':[r['id'] for r in details if not r['baseline_success'] and r['success']],
        'lost_ids':[r['id'] for r in details if r['baseline_success'] and not r['success']]}
    for name in ('rte','rre'):
        values = np.array([r[name] for r in details])
        summary.update({f'mean_{name}_all':float(values.mean()),f'median_{name}_all':float(np.median(values)),
                        f'p90_{name}_all':float(np.quantile(values,.9))})
    summary['by_source'] = {c:{'queries':sum(r['condition']==c for r in details),
        'success_count':sum(r['condition']==c and r['success'] for r in details),
        'strict_success_count_1m_2deg':sum(r['condition']==c and r['strict_success'] for r in details)}
        for c in sorted({r['condition'] for r in details})}
    return summary, details
