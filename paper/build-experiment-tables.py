#!/usr/bin/env python3
"""Render the fixed-protocol tables from the audited registration summaries."""
import argparse
import json
from pathlib import Path


PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / 'docs/results/comem-fine-paper-followup-v1'
BASE, HISTORY, V1, FULL = 'baseline', 'untrained-history', 'memory-42', 'absolute-42'
METHODS = {
    BASE: 'HOTFLoc++（RA-L 2026）',
    'kiss': 'KISS-Matcher（ICRA 2025）',
    'kiss-history': 'KISS-Matcher + 历史拼接',
    'egonn': 'EgoNN（RA-L 2022）',
    V1: r'\methodone{}',
    FULL: r'\methodtwo{}',
}
SCENES = {
    'qcat': 'QCAT 开发',
    'samford': 'Samford 全量',
    'cs-karawatha': 'CS-Karawatha 全量',
    'cs-venman': 'CS-Venman 全量',
    'riverside': 'MulRan Riverside',
    'dcc': 'MulRan DCC',
}
METRICS = 'main', 'strict'
CS_FORESTS = {'cs-karawatha': 'Karawatha', 'cs-venman': 'Venman'}
CITY_METHODS = (BASE, 'kiss', 'kiss-history', V1, FULL)
CS_METHODS = ('egonn', BASE, V1, FULL)


def read(name):
    return json.loads((RESULTS / name).read_text())


def table_line(*cells):
    return '    ' + ' & '.join(map(str, cells)) + r' \\'


def method_name(method):
    return (r'\rowcolor{tableresult} ' if method == FULL else '') + METHODS[method]


def highlight(label, best):
    return rf'\textbf{{{label}}}' if best else label


def format_scores(method, scores, show_counts=False):
    stats = scores.get(method)
    if stats is None:
        return ['--', '--']
    labels = []
    for metric in METRICS:
        value = stats[metric]
        label = f'{100 * value / stats["n"]:.2f}'
        if show_counts:
            label += f'（{value:,}）'
        best = max(s[metric] for s in scores.values())
        labels.append(highlight(label, value == best))
    return labels


def command(name, text):
    return f'\\newcommand{{\\{name}}}{{%\n{text}\n}}\n'


def forest_scores(population):
    return {method: {**values, 'n': population['queries'],
                     'median_rte': values['rte_median'], 'median_rre': values['rre_median']}
            for method, values in population['methods'].items()}


def cs_benchmark_rows(scenes, methods):
    """Use one schema for published and local rows, sharing retrieval explicitly."""
    rows = []
    labels = {BASE: 'HOTFLoc++', 'egonn': r'EgoNN$^{\dagger}$',
              V1: r'\methodone{}', FULL: r'\methodtwo{}'}
    for method in methods:
        label = (r'\rowcolor{tableresult} ' if method == FULL else '') + labels[method]
        cells = [label, 'MSGV']
        for scene in scenes:
            common = scene['macro']['original_and_selected_within30m']['methods']
            all_queries = scene['macro']['all_queries']['methods']
            cells.extend(f'{scene["macro"]["retrieval_pct"][key]:.1f}'
                         for key in ('10m_r1', '10m_r5', '30m_r1', '30m_r5'))
            cells.append('/'.join(highlight(f'{group[method]["main_pct"]:.1f}',
                group[method]['main_pct'] == max(group[m]['main_pct'] for m in CS_METHODS))
                for group in (common, all_queries)))
            for key in ('mean_rte', 'mean_rre'):
                displayed = f'{common[method][key]:.2f}'
                best_displayed = min(float(f'{common[m][key]:.2f}') for m in CS_METHODS)
                cells.append(highlight(displayed, float(displayed) == best_displayed))
        rows.append(table_line(*cells))
    return '\n'.join(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--draft', action='store_true', help='Allow explicitly pending results.')
    args = parser.parse_args()
    matched = read('matched-results.json')
    egonn = read('egonn-matched-results.json')
    forest_summary = read('cs-forest-full-results.json')
    assert forest_summary['complete'] and forest_summary['stop'] is None
    forests = {scene: forest_summary['forests'][forest] for scene, forest in CS_FORESTS.items()}
    for scene, count in (('cs-karawatha', 9549), ('cs-venman', 6398)):
        forest = forests[scene]
        assert forest['complete'] and forest['official'] == forest['eligible']['queries'] == count
    wild = read('wild-progress.json')
    if not args.draft:
        assert all(not scene['pending'] for scene in matched.values())
        assert wild['complete_pairs'] == 24 and wild['done'] == wild['planned'] == 48111
    assert wild['stop'] is None
    scores = {scene: result['populations']['eligible']['scores'] for scene, result in matched.items()}
    scores.update({scene: forest_scores(forest['eligible']) for scene, forest in forests.items()})
    for scene in ('qcat', 'samford'):
        assert egonn[scene]['egonn']['n'] == scores[scene][BASE]['n']
        for method in (BASE, V1, FULL):
            assert all(egonn[scene]['matched'][method][m] == scores[scene][method][m] for m in METRICS)
        scores[scene]['egonn'] = egonn[scene]['egonn']
    cs_protocol = read('cs-benchmark-protocol.json')['scenes']
    publication_audit = read('publication-protocol-audit.json')['scenes']
    for scene, summary in cs_protocol.items():
        assert summary['retrieval_success'] == summary['recall']['30m_r1']
        for method in CS_METHODS:
            source, result = scores[scene][method], summary['methods'][method]
            assert source['n'] == summary['queries']
            assert all(source[k] == result[k] for k in METRICS)
            assert all(abs(source[k] - result[k]) < 1e-7 for k in ('median_rte', 'median_rre'))
    content = '% Generated by paper/build-experiment-tables.py.\n'

    city_rows = []
    city_scores = [{m: scores[scene][m] for m in CITY_METHODS if m in scores[scene]}
                   for scene in ('riverside', 'dcc')]
    for m in CITY_METHODS:
        cells = [method_name(m), '0' if m in (BASE, 'kiss') else r'$\leq 3$']
        for scene in city_scores:
            cells.extend(format_scores(m, scene, show_counts=True))
        city_rows.append(table_line(*cells))
    content += command('CityMatchedRows', '\n'.join(city_rows))

    city_errors = read('compact-city-errors.json')['scenes']
    compact_city_rows = []
    compact_labels = {BASE: 'HOTFLoc++', 'kiss': 'KISS-Matcher',
                      'kiss-history': 'KISS-Matcher + 历史拼接', V1: r'\methodone{}', FULL: r'\methodtwo{}'}
    for method in CITY_METHODS:
        label = (r'\rowcolor{tableresult} ' if method == FULL else '') + compact_labels[method]
        cells = [label, '0' if method in (BASE, 'kiss') else r'$\leq 3$']
        for scene in ('riverside', 'dcc'):
            values = {m: scores[scene][m] for m in CITY_METHODS}
            cells.extend(format_scores(method, values))
            fixed = city_errors[scene]['methods']
            for field in ('mean_rte', 'mean_rre'):
                value = fixed[method][field]
                if value is None:
                    cells.append('--')
                else:
                    displayed = f'{value:.3f}'
                    best = min(float(f'{v[field]:.3f}') for v in fixed.values() if v[field] is not None)
                    cells.append(highlight(displayed, float(displayed) == best))
        compact_city_rows.append(table_line(*cells))
    content += command('CityCompactRows', '\n'.join(compact_city_rows))

    component_rows = []
    for scene, label in (('qcat', 'QCAT（753，开发集）'), ('samford', 'Samford（1,309）'),
                         ('riverside', 'Riverside（465）'), ('dcc', 'DCC（307）')):
        methods = (BASE, HISTORY, V1, FULL)
        values = scores[scene]
        cells = [label]
        for method in methods:
            cells.append(' / '.join(highlight(f'{values[method][metric]:,}',
                values[method][metric] == max(values[m][metric] for m in methods)) for metric in METRICS))
        component_rows.append(table_line(*cells))
    content += command('CoreComponentRows', '\n'.join(component_rows))

    for label, names in [('Forest', CS_FORESTS), ('Campus', ('qcat', 'samford'))]:
        audited = [publication_audit[name] for name in names]
        content += command(f'Cs{label}EgoBenchmarkRow', cs_benchmark_rows(audited, ('egonn',)))
        content += command(f'Cs{label}LocalBenchmarkRows', cs_benchmark_rows(audited, (BASE, V1, FULL)))

    campus_error_rows = []
    for method in (BASE, 'egonn', V1, FULL):
        cells = [method_name(method)]
        for scene in ('qcat', 'samford'):
            methods = cs_protocol[scene]['methods']
            for field in ('mean_rte', 'median_rte', 'mean_rre', 'median_rre'):
                cells.append(highlight(f'{methods[method][field]:.3f}',
                    methods[method][field] == min(methods[m][field] for m in CS_METHODS)))
        campus_error_rows.append(table_line(*cells))
    content += command('CsCampusErrorRows', '\n'.join(campus_error_rows))

    forest_error_rows = []
    error_fields = ('rte_mean', 'rte_median', 'rre_mean', 'rre_median')
    for method in (BASE, 'egonn', V1, FULL):
        cells = [method_name(method)]
        for scene in CS_FORESTS:
            stats = scores[scene][method]
            cells.extend(highlight(f'{stats[field]:.3f}',
                                  stats[field] == min(scores[scene][m][field] for m in CS_METHODS))
                         for field in error_fields)
        forest_error_rows.append(table_line(*cells))
    content += command('CsForestErrorRows', '\n'.join(forest_error_rows))

    transfer_rows = []
    def transfer_line(name, values):
        methods = (BASE, HISTORY, V1, FULL)
        best = {metric: max(values[m][metric] for m in methods if m in values) for metric in METRICS}
        rates = [' / '.join(highlight(f'{values[m][metric]:,}', values[m][metric] == best[metric])
                            for metric in METRICS) if m in values else '--' for m in methods]
        changes = [values[FULL][m] - values[V1][m] for m in METRICS]
        gain = ' / '.join(f'{x:+d}' if x else '0' for x in changes)
        return table_line(name, f'{values[BASE]["n"]:,}', *rates, gain)

    for scene, name in SCENES.items():
        transfer_rows.append(transfer_line(name, scores[scene]))
        if scene == 'samford':
            disjoint = matched[scene]['populations']['eligible_training_disjoint']['scores']
            transfer_rows.append(transfer_line(r'\quad 排除训练观测重叠', disjoint))
        if scene == 'cs-karawatha':
            disjoint = forest_scores(forests[scene]['eligible_training_disjoint'])
            transfer_rows.append(transfer_line(r'\quad 排除训练观测重叠', disjoint))
    content += command('TransferRows', '\n'.join(transfer_rows))

    wild_rows = []
    wild_methods = (BASE, V1, FULL)
    for forest in ('karawatha', 'venman'):
        for key, label in (('official_radius', '满足地图覆盖条件'), ('official_disjoint', '排除训练观测重叠')):
            group = wild['macros'].get(forest, {}).get(key)
            cells = []
            for method in wild_methods:
                if group:
                    cells.append(' / '.join(
                        highlight(f'{group[method][metric]:.2f}',
                                  group[method][metric] == max(group[m][metric] for m in wild_methods))
                        for metric in ('main_pct', 'strict_pct')))
                else:
                    cells.append('--')
            wild_rows.append(table_line(forest.title(), label, *cells))
    content += command('WildRows', '\n'.join(wild_rows))
    if wild['complete_pairs'] == 24:
        descriptions = []
        for forest in ('karawatha', 'venman'):
            group = wild['macros'][forest]['official_radius']
            gain = group[FULL]['strict_pct'] - group[BASE]['strict_pct']
            pairs = [p['official_radius'] for p in wild['pairs'] if p['scene'].startswith(f'wild-{forest}-')]
            strict_deltas = [p[FULL]['strict'] - p[V1]['strict'] for p in pairs]
            descriptions.append(f'{forest.title()} 相对 HOTFLoc++ 的严格成功率变化为 {gain:+.2f} 个百分点，'
                rf'相对 \methodone{{}} 的严格成功数在 {sum(x > 0 for x in strict_deltas)} 个序列对中增加、'
                f'在 {sum(x < 0 for x in strict_deltas)} 个序列对中下降')
        eligible = sum(p['official_radius'][BASE]['n'] for p in wild['pairs'])
        content += command('WildText', f'{wild["complete_pairs"]} 个序列对共评估 '
            f'{wild["done"]:,} 个查询与地图序列组合，其中 {eligible:,} 个满足 3 m 地图覆盖条件。'
            + '。'.join(descriptions) + '。')
    else:
        content += command('WildText', 'Venman 最后一组尚在测评。')
    (PAPER / 'sections/results-generated.tex').write_text(content)


if __name__ == '__main__':
    main()
