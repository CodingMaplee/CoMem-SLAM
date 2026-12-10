#!/usr/bin/env python3
"""Evaluate the released A checkpoint on the 24 sealed Wild record pairs."""
import gc
import importlib.util
from pathlib import Path
import shutil

import torch

from comem.evaluation.candidates import save_json
from comem.experiments.samford import REPO, read
from comem.training.coarse import sha256_file


ROOT = Path('/output/hotfloc/comem-fine-paper-wild-v1')
ORIGINAL = ROOT.parent / 'final-registration-v10'


def main():
    v10_path = REPO / 'scripts/run-hotfloc-final-registration-v10.py'
    spec = importlib.util.spec_from_file_location('paper_wild_v10', v10_path)
    v10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v10)
    prior = read(ORIGINAL / 'plan.json')
    assert v10.check(ORIGINAL)
    scenes = [row for row in prior['scenes'] if row['scene'].startswith('wild-')]
    assert len(scenes) == 24
    seed = str(prior['config']['primary_head_seed'])
    config = {**prior['config'], 'output': str(ROOT),
        'head_checkpoints': {seed: prior['config']['head_checkpoints'][seed]}}
    plan = dict(config=config, scenes=scenes, heads={seed: prior['heads'][seed]},
        parent_plan_sha256=sha256_file(ORIGINAL / 'plan.json'),
        runner_sha256=sha256_file(__file__),
        scope='Released primary A, only Wild scenes. Fixed record-specific Top20/MSGV, unchanged Wild preprocessing, '
              'raw and official GT reported. A new severe full-method result stops the cohort.')
    plan_path = ROOT / 'plan.json'
    if plan_path.exists():
        assert read(plan_path) == plan
    else:
        save_json(plan_path, plan)
    for row in scenes:
        name = row['scene']
        path = ROOT / name / 'manifest.json'
        source = ORIGINAL / name / 'manifest.json'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
        assert sha256_file(path) == row['manifest_sha256']
        if not v10.evaluate_scene(name, config, ROOT, plan):
            return
        gc.collect()
        torch.cuda.empty_cache()
    save_json(ROOT / 'complete.json', dict(pairs=len(scenes), queries=sum(s['queries'] for s in scenes),
        plan_sha256=sha256_file(plan_path)))


if __name__ == '__main__':
    main()
