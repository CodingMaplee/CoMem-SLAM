#!/usr/bin/env python3
"""Matched 256-update current-only control; existing released weights stay sealed."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from comem.evaluation.candidates import save_json
from comem.evaluation.temporal_alignment import pose_errors
from comem.experiments.samford import REPO, read, save_tensor
from comem.experiments import paper_ablation_v2 as current
from comem.models.current_competition_precenter_v3 import graph
from comem.training.coarse import load_frozen_base, parameter_digest, sha256_file
from misc.torch_utils import set_seed


CONFIG = REPO / 'config/hotfloc/paper-ablation-v2.json'


def setup():
    extra = read(CONFIG)
    parent = Path(extra['training_parent'])
    cfg = {**read(parent / 'plan.json')['config'], **extra}
    root = Path(cfg['output']) / 'current-only'
    root.mkdir(parents=True, exist_ok=True)
    paths = [parent / p for p in ('data.json', 'training-order.json', 'plan.json',
             'joint-within/step-000.pt', 'joint-within/best.pt')]
    paths += [REPO / p for p in ('config/hotfloc/active-backend.json',
              'comem/experiments/paper_ablation_v2.py', 'scripts/train-hotfloc-paper-current-v2.py',
              'config/hotfloc/paper-ablation-v2.json')]
    plan = dict(config=cfg, protected_sha256={str(p): sha256_file(p) for p in paths},
                training_queries=462, draws=512, target_observation=0,
                original_target_order_changed_only_by_removing_histories=True,
                model_inputs='Current/map points, logits and current-only geometric context; no history features, transforms, ages or hypotheses.',
                validation='Original QCAT753+Samford208 development records; transfer sets never select a checkpoint.',
                no_git_commit_or_push=True)
    if (root / 'plan.json').exists():
        assert read(root / 'plan.json') == plan
    else:
        save_json(root / 'plan.json', plan)
    set_seed(cfg['seed'])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    base, _, provenance = load_frozen_base(REPO)
    return cfg, root, parent, base, provenance


def summarize(rows):
    fixed = [r for r in rows if r['baseline']['success']]
    mean = lambda key, rr: float(np.mean([r['prediction'][key] for r in rr])) if rr else None
    return dict(queries=len(rows), success=sum(r['prediction']['success'] for r in rows),
                strict=sum(r['prediction']['strict'] for r in rows),
                new_severe=sum(r['baseline']['success'] and r['prediction']['rte'] > 10 for r in rows),
                mean_rte_original_success=mean('rte', fixed), mean_rre_original_success=mean('rre', fixed),
                mean_rte=mean('rte', rows), mean_rre=mean('rre', rows))


@torch.no_grad()
def validate(base, model, cfg, root, records, store, step):
    rows = []
    for i, record in enumerate(records, 1):
        row = record['row']; value = store.get(record)
        if step == 0:
            estimate = value['pack']['original']['estimated'].tolist()
            prediction = dict(estimated=estimate, reused_exact_zero_identity=True)
        else:
            prediction = current.infer(base, model, value, cfg)
        prediction.update(pose_errors(prediction['estimated'], row['truth_for_evaluation_only']))
        prediction['strict'] = prediction['rte'] < 1 and prediction['rre'] < 2
        rows.append(dict(id=row['id'], reference=row['reference'], group=row['validation_group'],
                         baseline=row['baseline'], prediction=prediction))
        if i % 64 == 0 or i == len(records):
            print(dict(stage='current-validation', step=step, done=i, total=len(records)), flush=True)
    result = dict(rows=rows, summary=summarize(rows),
                  by_group={g: summarize([r for r in rows if r['group'] == g]) for g in sorted({r['group'] for r in rows})},
                  step=step, completed=True, control_failures_retained=True)
    save_json(root / f'step-{step:03d}.json', result)
    return result['summary']


def preflight(cfg, root, parent, base):
    data = read(parent / 'data.json')['rows']
    assert len(data['train']) == 462 and len(data['validation']) == 961
    draws = read(parent / 'training-order.json')['draws']
    assert len(draws) == 512 and set(d['id'] for d in draws) == {r['row']['id'] for r in data['train']}
    model = graph(cfg)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 6788
    original = torch.load(parent / 'joint-within/step-000.pt', map_location='cpu', weights_only=True)['model']
    assert all(torch.equal(v.cpu(), original[k]) for k, v in model.state_dict().items())
    before = parameter_digest(base)
    store = current.CurrentStore(parent); probes = []
    for index in np.linspace(0, len(data['train']) - 1, 8, dtype=int):
        r = data['train'][int(index)]; value = store.get(r)
        prediction = current.infer(base, model, value, cfg)
        assert np.array_equal(prediction['estimated'], value['pack']['original']['estimated'].numpy())
        terms = current.objective(base, model, value, r['row']['truth_for_evaluation_only'], cfg)
        cal = torch.autograd.grad(terms['calibration'], model.residual.weight, retain_graph=True)[0]
        absolute = torch.autograd.grad(terms['frame'], model.residual.weight)[0]
        assert torch.isfinite(cal).all() and torch.isfinite(absolute).all()
        probes.append(dict(id=r['row']['id'], calibration_gradient=float(cal.norm()),
                           absolute_gradient=float(absolute.norm()), support=terms['gt_support']))
    assert sum(p['calibration_gradient'] > 0 for p in probes) >= 4
    assert sum(p['absolute_gradient'] > 1e-9 for p in probes) >= 4
    assert parameter_digest(base) == before and not any(p.requires_grad for p in base.parameters())
    save_json(root / 'preflight.json', dict(status='passed', probes=probes, same_seed42_initial_parameters=True,
              trainable_parameters=6788, exact_zero_current_replays=8, frozen_base_digest=before,
              no_history_model_inputs_or_hypotheses=True, joint_frame_weight=cfg['joint_frame_weight']))
    print(dict(stage='preflight', status='passed', probes=probes), flush=True)


def train(cfg, root, parent, base):
    assert read(root / 'preflight.json')['status'] == 'passed'
    if (root / 'training.json').exists():
        assert read(root / 'training.json')['completed']; return
    data = read(parent / 'data.json')['rows']; records = {r['row']['id']: r for r in data['train']}
    draws = read(parent / 'training-order.json')['draws']; model = graph(cfg)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    store = current.CurrentStore(parent); before = parameter_digest(base)
    best = None; history = []; recent = []; started = time.monotonic(); start = 0
    if (root / 'resume.pt').exists():
        saved = torch.load(root / 'resume.pt', map_location='cuda', weights_only=True)
        assert saved['plan_sha256'] == sha256_file(root / 'plan.json')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        start = saved['next_step']; best = tuple(saved['best']) if saved['best'] is not None else None
        history = read(root / 'history.json') if (root / 'history.json').exists() else []
    for step in range(start, cfg['updates'] + 1):
        if step % cfg['evaluate_every'] == 0:
            model.eval()
            checkpoint = dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                              step=step, arm='trained-current-only', plan_sha256=sha256_file(root / 'plan.json'))
            save_tensor(root / f'step-{step:03d}.pt', checkpoint)
            summary = validate(base, model, cfg, root, data['validation'], store, step)
            rank = (summary['new_severe'], -summary['success'], -summary['strict'],
                    summary['mean_rte_original_success'], summary['mean_rre_original_success'])
            if best is None or rank < best:
                best = rank; save_tensor(root / 'best.pt', {**checkpoint, 'summary': summary})
            chosen = torch.load(root / 'best.pt', map_location='cpu', weights_only=True)['step']
            history.append(dict(step=step, summary=summary, best_step=chosen))
            save_json(root / 'history.json', history)
            print(dict(stage='current-checkpoint', step=step, best_step=chosen, summary=summary), flush=True)
        if step == cfg['updates']: break
        model.train(); optimizer.zero_grad(set_to_none=True)
        for draw in draws[step*cfg['accumulate']:(step+1)*cfg['accumulate']]:
            record = records[draw['id']]
            terms = current.objective(base, model, store.get(record), record['row']['truth_for_evaluation_only'], cfg)
            assert torch.isfinite(terms['loss'])
            (terms['loss'] / cfg['accumulate']).backward()
            recent.append({k: float(v.detach()) if isinstance(v, torch.Tensor) else v for k, v in terms.items()})
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
        assert torch.isfinite(norm); optimizer.step()
        if (step + 1) % 20 == 0:
            print(dict(stage='current-train', step=step+1, gradient_norm=float(norm), terms=recent[-1]), flush=True)
            save_tensor(root / 'resume.pt', dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        next_step=step+1, best=best, plan_sha256=sha256_file(root / 'plan.json')))
            save_json(root / 'training-progress.json', dict(step=step+1, last_training=recent[-1]))
    assert parameter_digest(base) == before
    save_json(root / 'training.json', dict(completed=True, updates=cfg['updates'], query_draws=len(draws),
              training_queries=len(records), history=history, seconds=time.monotonic()-started,
              no_history_inputs_or_pose_hypotheses=True, frozen_base_unchanged=True))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=('preflight', 'train'))
    args = parser.parse_args(); cfg, root, parent, base, _ = setup()
    if args.stage == 'preflight': preflight(cfg, root, parent, base)
    else: train(cfg, root, parent, base)


if __name__ == '__main__':
    main()
