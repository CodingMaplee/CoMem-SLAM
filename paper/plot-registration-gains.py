#!/usr/bin/env python3
"""Present frozen registration outcomes using paired changes and joint thresholds."""

import argparse
import hashlib
import json
from math import acos, degrees, dist, isfinite
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
SCENES = (
    ('cs-karawatha', 'CS-Karawatha', 9549),
    ('cs-venman', 'CS-Venman', 6398),
    ('qcat', 'QCAT (development)', 753),
    ('samford', 'Samford', 1309),
    ('riverside', 'Riverside', 465),
    ('dcc', 'DCC', 307),
)
METHODS = ('baseline', 'memory-42', 'absolute-42')
TRANSLATION = (.25, .5, 1., 1.5, 2., 3.)
ROTATION = (.5, 1., 2., 3., 5., 10.)


def read(path):
    return json.loads(path.read_text())


def errors(pose, truth):
    rte = dist([r[3] for r in pose[:3]], [r[3] for r in truth[:3]])
    trace = sum(pose[i][j] * truth[i][j] for i in range(3) for j in range(3))
    return rte, degrees(acos(max(-1., min(1., (trace - 1.) / 2.))))


def prepare(folder):
    root = REPO / 'outputs/hotfloc'
    protocol = read(REPO / 'docs/results/comem-fine-paper-followup-v1/cs-benchmark-protocol.json')
    matched = read(REPO / 'docs/results/comem-fine-paper-followup-v1/matched-results.json')
    provenance, source_count = hashlib.sha256(), 0

    def source(path):
        nonlocal source_count
        raw = path.read_bytes()
        provenance.update(str(path.relative_to(REPO)).encode() + b'\0' + hashlib.sha256(raw).digest())
        source_count += 1
        return json.loads(raw)

    qcat = source(root / 'absolute-expanded-v7/joint-within/step-256.json')
    records, summaries = {}, {}
    for scene, _, total in SCENES:
        if scene == 'qcat':
            samples = []
            for row in qcat['rows']:
                if not row['id'].startswith('QCAT/'):
                    continue
                pair = source(root / 'geotransformer-full-benchmark-v1/qcat/registration'
                              / (Path(row['id']).stem + '.json'))
                assert pair['id'] == row['id'] and pair['reference'] == row['reference']
                truth = pair['upstream_truth_for_evaluation_only']
                samples.append(dict(id=row['id'], errors={method: errors(row[key]['estimated'], truth)
                    for method, key in zip(METHODS, ('baseline', 'v1', 'prediction'))}))
        else:
            if scene.startswith('cs-'):
                prefix = 'K' if scene == 'cs-karawatha' else 'V'
                paths = sorted((root / 'comem-fine-cs-forest-full-v1/records').glob(f'{prefix}-0[1-4]/registration/*.json'))
            else:
                parent = 'comem-fine-paper-samford-v1' if scene == 'samford' else 'final-registration-v10'
                paths = sorted((root / parent / scene / 'registration').glob('*.json'))
            samples = []
            for path in paths:
                row = source(path)
                if not row['original_radius_query_eligible']:
                    continue
                samples.append(dict(id=row['id'], errors={method: (
                    row['predictions'][method]['upstream_gt']['rte'],
                    row['predictions'][method]['upstream_gt']['rre']) for method in METHODS}))
        assert len(samples) == len({r['id'] for r in samples}) == total
        assert all(isfinite(x) for row in samples for pair in row['errors'].values() for x in pair)
        summary = {}
        for metric, t, r in (('main', 2., 5.), ('strict', 1., 2.)):
            flags = {m: [row['errors'][m][0] < t and row['errors'][m][1] < r for row in samples] for m in METHODS}
            count = {m: sum(f) for m, f in flags.items()}
            expected = (protocol['scenes'][scene]['methods'] if scene in protocol['scenes']
                        else matched[scene]['populations']['eligible']['scores'])
            assert all(count[m] == expected[m][metric] for m in METHODS), (scene, metric, count)
            recovered = sum(b and not a for a, b in zip(flags['baseline'], flags['absolute-42']))
            lost = sum(a and not b for a, b in zip(flags['baseline'], flags['absolute-42']))
            assert count['absolute-42'] - count['baseline'] == recovered - lost
            summary[metric] = dict(counts=count, recovered=recovered, lost=lost,
                net_pp=100 * (recovered - lost) / total,
                relative_failure_reduction=100 * (recovered - lost) / (total - count['baseline']))
        records[scene], summaries[scene] = samples, summary
        print(scene, total, summary, flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(model='Frozen CoMem-Fine A2; original ordered Top-20 and MSGV reference.',
        truth='Original suite-configured upstream evaluation truth.',
        population='All queries in the existing CS cohorts and radius-eligible urban cohorts; includes failures.',
        source_files=source_count, ordered_source_digest=provenance.hexdigest(), scenes=summaries, records=records,
        joint_translation_thresholds_m=TRANSLATION, joint_rotation_thresholds_deg=ROTATION)
    (folder / 'registration-gains.json').write_text(json.dumps(data, indent=2) + '\n')


def plot(folder, figures):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.lines import Line2D

    data = read(folder / 'registration-gains.json')
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.right': False, 'axes.spines.top': False, 'pdf.fonttype': 42})
    recovered_color, lost_color, net_color = '#087E75', '#C16B4A', '#253E52'

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.6), sharey=True)
    fig.subplots_adjust(left=.235, right=.98, bottom=.20, top=.87, wspace=.20)
    for ax, metric, title in zip(axes, ('main', 'strict'), (
            '(a) Main: <2 m and <5 deg', '(b) Strict: <1 m and <2 deg')):
        for i, (scene, _, n) in enumerate(SCENES):
            s = data['scenes'][scene][metric]
            up, down = 100*s['recovered']/n, 100*s['lost']/n
            ax.barh(i, up, height=.56, color=recovered_color)
            ax.barh(i, -down, height=.56, color=lost_color)
            ax.scatter(s['net_pp'], i, color=net_color, s=28, zorder=4, edgecolors='white', linewidths=.6)
            ax.text(up+.20, i, str(s['recovered']), va='center', fontsize=11, color=recovered_color)
            if down:
                ax.text(-down-.20, i, str(s['lost']), va='center', ha='right', fontsize=11, color=lost_color)
        ax.axvline(0, color='#81919B', linewidth=.8)
        ax.set(title=title, xlim=(-5.6, 12.5), xticks=(-4, 0, 4, 8, 12),
            xlabel='Changed queries (% of cohort)')
        ax.set_yticks(range(len(SCENES)), [f'{label}\n(n={n:,})' for _, label, n in SCENES])
        ax.tick_params(axis='y', length=0, labelsize=11)
        ax.grid(axis='x', color='#DFE6EA', linewidth=.6)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=recovered_color, label='Baseline failure recovered'),
        Patch(color=lost_color, label='Baseline success lost'),
        Line2D([], [], color=net_color, marker='o', linestyle='', label='Net success-rate gain')],
        loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.57, .015), fontsize=10)
    for extension in ('pdf', 'png'):
        fig.savefig(figures / f'paired-registration-gains.{extension}', dpi=180,
                    bbox_inches='tight', pad_inches=.06)
    plt.close(fig)

    grids = []
    for scene, _, n in SCENES:
        rows = data['records'][scene]
        grid = []
        for rot in ROTATION:
            line = []
            for trans in TRANSLATION:
                counts = {m: sum(row['errors'][m][0] < trans and row['errors'][m][1] < rot for row in rows)
                    for m in ('baseline', 'absolute-42')}
                line.append(100*(counts['absolute-42'] - counts['baseline'])/n)
            grid.append(line)
        grids.append(np.asarray(grid))
    bound = max(abs(float(g.min())) for g in grids)
    bound = max(bound, max(float(g.max()) for g in grids))
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 6.4))
    fig.subplots_adjust(left=.073, right=.88, top=.90, bottom=.13, wspace=.35, hspace=.55)
    for ax, grid, (_, label, n) in zip(axes.flat, grids, SCENES):
        mesh = ax.imshow(grid, origin='lower', cmap='BrBG', norm=norm, aspect='auto')
        for y in range(len(ROTATION)):
            for x in range(len(TRANSLATION)):
                value = grid[y, x]
                ax.text(x, y, f'{value:.1f}', ha='center', va='center', fontsize=8.6,
                    color='white' if abs(value) > bound*.65 else '#233840')
        ax.add_patch(Rectangle((3.5, 3.5), 1, 1, fill=False, edgecolor='black', linewidth=1.6))
        ax.add_patch(Rectangle((1.5, 1.5), 1, 1, fill=False, edgecolor='black', linewidth=1.6, linestyle='--'))
        ax.set(title=f'{label}\n(n={n:,})', xticks=range(len(TRANSLATION)), xticklabels=TRANSLATION,
            yticks=range(len(ROTATION)), yticklabels=ROTATION,
            xlabel='Translation threshold (m)', ylabel='Rotation threshold (deg)')
        ax.tick_params(labelsize=9.5)
    colorbar = fig.colorbar(mesh, cax=fig.add_axes([.92, .19, .018, .62]))
    colorbar.set_label('Success-rate gain (percentage points)', fontsize=10)
    fig.text(.48, .025, 'Solid outline: main criterion. Dashed outline: strict criterion. All queries included.',
        ha='center', fontsize=9)
    for extension in ('pdf', 'png'):
        fig.savefig(figures / f'joint-threshold-gains.{extension}', dpi=180,
                    bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
    print('Joint-threshold gain range', min(float(g.min()) for g in grids), max(float(g.max()) for g in grids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'plot'))
    parser.add_argument('--data-dir', type=Path, default=REPO / 'outputs/hotfloc/paper-presentation-v1')
    parser.add_argument('--figures-dir', type=Path, default=REPO / 'paper/figures')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.data_dir)
    else:
        plot(args.data_dir, args.figures_dir)


if __name__ == '__main__':
    main()
