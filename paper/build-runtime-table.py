#!/usr/bin/env python3
"""Render the fixed reference runtime table from complete paired measurements."""
import json
from pathlib import Path
from statistics import median, quantiles

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent / 'records/runtime'
METHODS = {
    'baseline': 'HOTFLoc++',
    'untrained-history': '历史融合（固定匹配器）',
    'memory-42': r'\methodone{}',
    'absolute-42': r'\methodtwo{}',
}
SCENES = {'qcat': 'QCAT（开发）', 'riverside': 'Riverside'}


def load(path):
    return json.loads(path.read_text())


def metrics(rows, mode):
    times = [1000 * row[mode]['seconds'] for row in rows]
    peak = max(row[mode]['peak_bytes'] for row in rows) / (1024 * 1024)
    return median(times), quantiles(times, n=20, method='inclusive')[-1], peak


def main():
    latex_rows = []
    common_device = None
    for scene, display in SCENES.items():
        directory = ROOT / scene
        plan = load(directory / 'plan.json')
        ids = [row['id'] for row in plan['samples']]
        assert len(ids) == len(set(ids)) == 48
        latex_rows.append(r'\multicolumn{6}{@{}l}{\textbf{' + display + r'，48 条}} \\')
        for method, label in METHODS.items():
            run = load(directory / (method + '.json'))
            assert run['pose_replayed'] and [row['id'] for row in run['rows']] == ids
            assert run['history'] == (0 if method == 'baseline' else 3)
            device = (run['gpu'], run['torch_version'], run['cuda_version'], run['threads'])
            if common_device is None:
                common_device = device
            assert device == common_device
            values = [metrics(run['rows'], key) for key in ('cached', 'online')]
            print(scene, method, values)
            cells = [label, str(run['history'])]
            for mid, p95, peak in values:
                cells += [f'{mid:.1f} / {p95:.1f}', f'{peak:.1f}']
            latex_rows.append(' & '.join(cells) + r' \\')
        if scene != tuple(SCENES)[-1]:
            latex_rows.append(r'\addlinespace[3pt]')
    out = ['% Generated from completed paired runtime measurements.',
           r'\newcommand{\RuntimeRows}{%', *latex_rows, '}']
    (PAPER / 'sections/runtime-generated.tex').write_text('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
