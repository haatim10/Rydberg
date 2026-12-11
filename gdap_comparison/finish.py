"""Package audited main results, timing and separately frozen extensions.

Reporting only. Final packaging requires both timing windows and the complete
longer-search and negative-SNR reports. Frozen scientific inputs are read-only.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/gdap_comparison_20261102'
LONG_OUT = ROOT / 'results/gdap_long_search_20261102'
NEGATIVE_OUT = ROOT / 'results/gdap_negative_snr_20261102'
LABELS = {'gdap': 'Affine GDAP', 'fast_gdap': 'Affine Fast GDAP',
          'hs1': 'Rician HS-GS, 1 sweep', 'hs4': 'Rician HS-GS, 4 sweeps',
          'em100': 'Rician EM100', 'adaptive_mean': 'Learned controller',
          'receiver_mean': 'Complete proposed receiver', 'compact_sparse': 'Sparse + EM'}
REGIONS = {'all': 'ALL 153 SETTINGS', 'ordinary': 'ORDINARY SNR: 0-20 dB',
           'weak_target': 'WEAK-REFERENCE TARGET: RSR 5 dB, SNR >30 dB',
           'high': 'HIGH SNR: >=40 dB'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def interval(values):
    return f'[{values[0]:+.6f}, {values[1]:+.6f}]'


def direction(values, positive, negative):
    if values[0] > 0:
        return positive
    if values[1] < 0:
        return negative
    return 'the interval includes zero; a directional improvement is not established'


def preflight(out, long_out, negative_out):
    """Validate all required results before changing any exported artifact."""
    summary, protocol, audit, timing = [read(out / name) for name in
        ('comparison_summary.json', 'protocol.json', 'audit.json', 'timing_summary.json')]
    long_summary, scope = [read(long_out / name) for name in ('long_search_summary.json', 'long_search_scope.json')]
    protocol_hash = sha(out / 'protocol.json')
    require(summary['status'] == 'complete' and len(summary['cells']) == 153, 'Main comparison is incomplete')
    require(audit.get('passed') is True and audit.get('cells_passed') == 153, 'Main audit must pass all 153 cells')
    require(summary['protocol_sha256'] == audit['protocol_sha256'] == protocol_hash, 'Main protocol binding mismatch')
    require(audit['audit_source_sha256'] == sha(ROOT / 'gdap_comparison/audit.py'),
            'Main audit implementation changed after verification')
    require(audit['checks']['complete_serial_timing']['passed'] is True, 'Timing must pass the audit')
    require(audit['checks']['reported_values']['passed'] is True and audit['checks']['reported_values'].get('present') is True,
            'Complete reported values must pass the audit')
    require(audit['checks']['reported_values']['summary_sha256'] == sha(out / 'comparison_summary.json'),
            'Main summary changed after its audit')
    require(audit['checks']['reported_values']['report_source_sha256'] == sha(ROOT / 'gdap_comparison/report.py'),
            'Main plotting code changed after its audit')
    require(timing['status'] == 'complete' and set(timing['windows']) == {'1', '2'}, 'Both timing windows are required')
    require(timing['protocol_sha256'] == protocol_hash, 'Timing protocol mismatch')
    for name, expected in timing['source_hashes'].items():
        require(sha(out / name) == expected, f'Timing source changed: {name}')
    for number in (1, 2):
        window = read(out / f'timing_window{number}.json')
        require(window['window'] == number and window['protocol_sha256'] == protocol_hash, 'Timing window binding mismatch')
        require(len(window['records']) == timing['windows'][str(number)]['total_calls'] == 5508, 'Incomplete timing window')
        require(window['complete_calls'] and window['batch_size'] == window['cpu_threads'] == 1, 'Timing is not complete serial inference')
    require(long_summary['status'] == 'complete', 'Longer-search report is incomplete')
    require(long_summary['main_protocol_sha256'] == protocol_hash, 'Diagnostic belongs to a different main campaign')
    require(long_summary['diagnostic_scope_sha256'] == sha(long_out / 'long_search_scope.json'), 'Diagnostic scope changed')
    require(long_summary['comparison_protocol_sha256'] == scope['comparison_protocol_sha256'] == sha(long_out / 'protocol.json'),
            'Diagnostic protocol mismatch')
    require(len(scope['cells']) == len(long_summary['cells']) == 6 and long_summary['count_per_cell'] == 32 and
            long_summary['independent_anchors'] == 96 and long_summary['condition_cases'] == 192, 'Diagnostic scope/count mismatch')
    require(long_summary['budget_order'] == ['25/100', '25/200', '100/200'], 'Unexpected diagnostic budgets')
    expected_cells = {f'{c["regime"]}_rsr{c["reference_db"]:g}_snr{c["snr_db"]:g}' for c in scope['cells']}
    require(set(long_summary['exact_observation_pairing_verified_cells']) == expected_cells, 'Diagnostic observation pairing incomplete')
    require(set(long_summary['methods']) == set(protocol['control_methods']), 'Diagnostic omits a method')
    for name, expected in long_summary['sources'].items():
        source = out / name[5:] if name.startswith('main/') else long_out / name
        require(sha(source) == expected, f'Diagnostic source changed: {name}')
    long_audit = read(long_out / 'long_search_audit.json')
    require(long_audit.get('passed') is True and long_audit.get('source_summaries_verified') is True,
            'Longer-search raw data and reported values must pass their independent audit')
    for key, path in {
            'frozen_scope_sha256': long_out / 'long_search_scope.json',
            'long_protocol_sha256': long_out / 'protocol.json',
            'main_protocol_sha256': out / 'protocol.json',
            'summary_sha256': long_out / 'long_search_summary.json',
            'table_sha256': long_out / 'long_search_table.csv',
            'driver_sha256': ROOT / 'gdap_comparison/long_search.py',
            'figure_generator_sha256': ROOT / 'gdap_comparison/long_search_figures.py',
            'figure_validation_sha256': long_out / 'long_search_figure_validation.json'}.items():
        require(long_audit.get(key) == sha(path), f'Longer-search audit binding changed: {key}')
    require(long_audit.get('raw_method_cell_records') == 24 and
            long_audit.get('exact_observation_pairing_checks') == 48 and
            long_audit.get('visual_review_passed') is True, 'Longer-search audit/review is incomplete')
    require(set(long_audit['figure_hashes']) == {f'gdap_long_search.{extension}' for extension in ('png','pdf','svg')},
            'Longer-search figure audit is incomplete')
    for name, expected in long_audit['figure_hashes'].items():
        require(sha(long_out / 'figures' / name) == expected, f'Longer-search figure changed after review: {name}')
    require(scope['frozen_unix'] >= protocol['frozen_unix'], 'Unexpected main/secondary scope chronology')
    negative = read(negative_out / 'negative_snr_summary.json')
    negative_protocol = read(negative_out / 'protocol.json')
    require(negative['status'] == 'complete' and len(negative['cells']) == 18, 'Negative-SNR extension is incomplete')
    require(negative['protocol_sha256'] == sha(negative_out / 'protocol.json') and
            negative['parent_protocol_sha256'] == negative_protocol['parent_protocol_sha256'] == protocol_hash,
            'Negative-SNR protocol binding mismatch')
    require(negative['independent_anchors'] == 1152 and negative['condition_cases'] == 2304,
            'Unexpected negative-SNR anchor/case count')
    require(negative_protocol['snrs'] == [-10., -5.] and negative_protocol['count'] == 128 and
            negative_protocol['selection_steps'] == 25 and negative_protocol['final_steps'] == 100 and
            negative_protocol['snapshots'] == [200], 'Negative-SNR estimator settings changed')
    require(negative_protocol['parent_implementation_hashes'] == protocol['implementation_hashes'] and
            negative_protocol['checkpoint_hashes'] == protocol['checkpoint_hashes'], 'Extension estimator/checkpoint mismatch')
    require(negative_protocol['extension_source_sha256'] == sha(ROOT / 'gdap_comparison/extension.py'),
            'Frozen negative-SNR implementation changed')
    expected_negative = {f'{regime}_rsr{ref:g}_snr{snr:g}' for regime, _ in protocol['regimes']
                         for ref in protocol['rsrs'] for snr in (-10., -5.)}
    require({cell['cell'] for cell in negative['cells']} == expected_negative and
            all(cell['count'] == 128 for cell in negative['cells']), 'Negative-SNR cell coverage mismatch')
    for name, expected in negative['source_hashes'].items():
        require(sha(negative_out / name) == expected, f'Negative-SNR report source changed: {name}')
    ledger = read(negative_out / 'figures/extended_plot_values.json')
    require(ledger['parent_summary_sha256'] == sha(out / 'comparison_summary.json') and
            ledger['negative_summary_sha256'] == sha(negative_out / 'negative_snr_summary.json') and
            ledger['no_new_pooled_primary_statistics'] is True, 'Extended plot data binding mismatch')
    negative_audit = read(negative_out / 'audit_negative.json')
    require(negative_audit.get('passed') is True and negative_audit.get('cells_passed') == 18 and
            negative_audit.get('cells_expected') == 18 and negative_audit.get('no_cases_omitted') is True,
            'Negative-SNR audit must pass all 18 cells')
    require(negative_audit['protocol_sha256'] == negative['protocol_sha256'] and
            negative_audit['parent_protocol_sha256'] == protocol_hash and
            negative_audit['audit_source_sha256'] == sha(ROOT / 'gdap_comparison/audit_negative.py'),
            'Negative-SNR audit protocol/source binding mismatch')
    require(negative_audit['checks']['reported_values']['passed'] is True and
            negative_audit['checks']['reported_values']['summary_sha256'] == sha(negative_out / 'negative_snr_summary.json'),
            'Negative-SNR summary changed after its audit')
    figure_audit = negative_audit['checks']['expanded_figures']
    require(figure_audit['passed'] is True and figure_audit['lines'] == 90 and figure_audit['files'] == 12 and
            figure_audit['ledger_sha256'] == sha(negative_out / 'figures/extended_plot_values.json') and
            figure_audit['parent_audit_sha256'] == sha(out / 'audit.json'), 'Extended figure audit binding changed')
    require(ledger['report_source_sha256'] == sha(ROOT / 'gdap_comparison/extended_figures.py') and
            ledger['parent_report_source_sha256'] == sha(ROOT / 'gdap_comparison/report.py') and
            ledger['parent_protocol_sha256'] == protocol_hash and
            ledger['negative_protocol_sha256'] == negative['protocol_sha256'] and
            ledger['zero_display_floor'] == 1e-6, 'Extended renderer/protocol/display convention changed')
    require(negative_audit['checked_file_sha256'].get(str((ROOT / 'gdap_comparison/audit.py').resolve())) ==
            sha(ROOT / 'gdap_comparison/audit.py'), 'Negative-SNR audit helper changed after verification')
    require(len(ledger['generated_hashes']) == 12, 'Extended figure hash inventory is incomplete')
    for name, expected in ledger['generated_hashes'].items():
        require(sha(negative_out / 'figures' / name) == expected, f'Extended figure changed after its audit: {name}')
    combined_rows = summary['cells'] + negative['cells']
    require(len({cell['cell'] for cell in combined_rows}) == 171 and
            sum(cell['count'] for cell in combined_rows) == 21888, 'Extended grid/case count mismatch')
    plot_methods = {'nmse_db': set(LABELS) - {'hs4'}, 'ber': (set(LABELS) - {'hs4'}) | {'perfect_csi'}}
    plot_keys = set()
    for curve in ledger['values']:
        key = (curve['metric'], curve['range'], curve['rsr'], curve['method'])
        require(key not in plot_keys, 'Duplicate extended plot curve')
        plot_keys.add(key)
        require(curve['metric'] in plot_methods and curve['method'] in plot_methods[curve['metric']],
                'Unexpected method in an extended plot')
        maximum = {'full': 60, 'ordinary': 20}[curve['range']]
        selected = [row for row in combined_rows if row['rsr'] == curve['rsr'] and row['snr'] <= maximum]
        snrs = sorted({row['snr'] for row in selected})
        require(curve['snrs'] == snrs and len(curve['values']) == len(snrs), 'Extended plot SNR coverage mismatch')
        for snr, actual in zip(snrs, curve['values']):
            values = [row['methods'][curve['method']][curve['metric']] for row in selected if row['snr'] == snr]
            require(len(values) == 3 and math.isfinite(actual) and
                    math.isclose(actual, sum(values)/len(values), rel_tol=2e-12, abs_tol=2e-12),
                    f'Extended plot curve does not match its three path regimes: {key}/{snr}')
        expected_zeros = [snr for snr, value in zip(snrs, curve['values']) if value == 0] if curve['metric'] == 'ber' else []
        require(curve['zero_snrs'] == expected_zeros and
                curve['zero_display_floor'] == (1e-6 if curve['metric'] == 'ber' else None),
                'Extended zero-BER marker convention does not match exact observed values')
    expected_keys = {(metric, view, ref, method) for metric, methods in plot_methods.items()
                     for view in ('ordinary', 'full') for ref in protocol['rsrs'] for method in methods}
    require(plot_keys == expected_keys and len(plot_keys) == 90,
            'Extended plot families are incomplete')
    figures = ('gdap_receiver_nmse', 'gdap_classical_nmse', 'gdap_receiver_ber', 'gdap_receiver_ber_full',
               'gdap_paired_gains', 'gdap_iteration_sensitivity', 'gdap_accuracy_runtime')
    negative_figures = tuple(f'gdap_receiver_{metric}_extended_{view}' for metric in ('nmse', 'ber')
                             for view in ('ordinary', 'full'))
    for folder, names in ((out / 'figures', figures), (long_out / 'figures', ('gdap_long_search',)),
                          (negative_out / 'figures', negative_figures)):
        for name in names:
            for extension in ('png', 'pdf', 'svg'):
                path = folder / f'{name}.{extension}'
                require(path.is_file() and path.stat().st_size > 0, f'Missing figure: {path}')
    for path in (out / 'comparison_table.csv', out / 'accuracy_runtime_table.csv', out / 'audit_curve_values.json',
                 out / 'unit_test_record.json', long_out / 'long_search_table.csv',
                 negative_out / 'negative_snr_table.csv'):
        require(path.is_file(), f'Missing evidence: {path}')
    return summary, protocol, audit, timing, long_summary, scope, negative


def region_lines(summary):
    lines = ['', 'REGIONAL RESULTS AND PAIRED UNCERTAINTY',
             'Positive gain or BER reduction favors the named method over affine GDAP.',
             'Declared whole-grid HS1 and complete-receiver contrasts use 98.75% familywise-adjusted intervals; other intervals are descriptive 95%.']
    for region, title in REGIONS.items():
        block = summary['regions'][region]
        lines += ['', f'{title} ({block["cells"]} conditions)',
                  'Method | NMSE (dB) | gain over GDAP (dB), interval | BER (%) | BER reduction (percentage points), interval']
        for name, label in LABELS.items():
            value, contrast = block['methods'][name], block['contrasts'][name]
            adjusted = region == 'all' and name in ('hs1', 'receiver_mean')
            level = '98.75%' if adjusted else '95%'
            nmse_ci = contrast['familywise98_75_nmse_ci'] if adjusted else contrast['ci95_db']
            ber_ci = contrast['familywise98_75_ber_ci_pp'] if adjusted else contrast['ber_reduction_ci95_pp']
            lines.append(f'{label} | {value["mean_setting_nmse_db"]:.6f} | {contrast["gain_over_gdap_db"]:+.6f}, '
                         f'{level} {interval(nmse_ci)} | {100*value["ber"]:.6f} | '
                         f'{contrast["ber_reduction_percentage_points"]:+.6f}, {level} {interval(ber_ci)}')
        best_nmse = min(LABELS, key=lambda name: block['methods'][name]['mean_setting_nmse_db'])
        minimum_ber = min(block['methods'][name]['ber'] for name in LABELS)
        best_ber = [LABELS[name] for name in LABELS if block['methods'][name]['ber'] == minimum_ber]
        lines.append(f'Lowest observed mean-setting NMSE among primary-budget methods: {LABELS[best_nmse]}.')
        lines.append(f'Lowest observed BER: {", ".join(best_ber)}. These are descriptive rankings on this grid.')
    lines += ['', 'DECLARED WHOLE-GRID CONTRASTS']
    for name in ('hs1', 'receiver_mean'):
        contrast = summary['regions']['all']['contrasts'][name]
        nmse = direction(contrast['familywise98_75_nmse_ci'], 'the adjusted paired interval favors this method',
                         'the adjusted paired interval favors affine GDAP')
        ber = direction(contrast['familywise98_75_ber_ci_pp'], 'the adjusted paired interval favors this method',
                        'the adjusted paired interval favors affine GDAP')
        lines.append(f'{LABELS[name]} versus affine GDAP: NMSE, {nmse}; BER, {ber}.')
    return lines


def timing_lines(timing):
    lines = ['', 'FRESH CURRENT-HOST COMPLETE INFERENCE TIME',
             'Each window contains 5,508 complete single-observation calls: 153 settings, 3 timing anchors per setting and 12 separately executed method/model fits.',
             'One CPU thread is used. Both windows follow numerical accuracy jobs; no historical runtimes are substituted.',
             'Neural-family percentiles pool individual fixed-model calls. The three fits are not an ensemble.',
             'Reported p90 is the larger of two window p90s for that method/region. The maximum is the largest observed call; neither is a hard runtime guarantee.',
             'Timing uses 100 final classical updates. Additional 200-update accuracy snapshots and the 100/200 diagnostic are excluded.']
    for region in ('all', 'ordinary', 'weak_target'):
        lines += ['', REGIONS[region],
                  'Method | window1 median / p90 (ms) | window2 median / p90 (ms) | slower p90 (ms) | maximum observed (ms)']
        for name, label in LABELS.items():
            value = timing['comparison'][region][name]
            first, second = value['window1'], value['window2']
            lines.append(f'{label} | {first["median_ms"]:.6f} / {first["p90_ms"]:.6f} | '
                         f'{second["median_ms"]:.6f} / {second["p90_ms"]:.6f} | '
                         f'{value["slower_p90_ms"]:.6f} | {value["maximum_observed_ms"]:.6f}')
    lines += ['Full calls include every required operation: rank search, validation, initialization/restart, refit, backtracking, structural processing and receiver recovery, where applicable.',
              'Model loading, observation generation and BER decoding are excluded. The accuracy-runtime plot uses a logarithmic time axis.']
    return lines


def long_search_lines(summary, scope):
    lines = ['', 'SECONDARY LONGER-SEARCH DIAGNOSTIC: SAME OBSERVATIONS, THREE BUDGETS',
             'Scope was fixed before inspecting numerical outcomes, after main collection had begun. This is a separately frozen secondary diagnostic, not part of the original main protocol.',
             'Six cells: RSR 12 dB; SNR 0 and 20 dB; paths 2, 4, random 3-7. First 32 anchors per regime: 96 independent channels and 192 coupled SNR cases.',
             'All three budgets use those identical 32-anchor subsets. The 128-anchor main means are not substituted for the short-budget comparison.',
             'Budget notation is candidate-rank updates / final all-pilot refit updates.',
             '25/100 is the main budget; 25/200 keeps its selected rank and lengthens refitting; 100/200 uses a longer rank search and the same 200-update refit.',
             'Method | 25/100 NMSE (dB) | 25/200 NMSE (dB) | 100/200 NMSE (dB) | rank changed (%)']
    for name in scope['methods']:
        value = summary['methods'][name]
        points = [value['budgets'][budget]['mean_setting_nmse_db'] for budget in ('25/100', '25/200', '100/200')]
        lines.append(f'{LABELS[name]} | {points[0]:.6f} | {points[1]:.6f} | {points[2]:.6f} | '
                     f'{100*value["rank_changed_fraction"]:.4f}')
    lines += ['', 'BUDGET EFFECTS ON THIS SUBSET',
              'Positive gain means lower NMSE after adding computation. All intervals here are descriptive paired 95% intervals.']
    for name in scope['methods']:
        value = summary['methods'][name]
        budgets = value['budgets']
        refit_gain = budgets['25/100']['mean_setting_nmse_db'] - budgets['25/200']['mean_setting_nmse_db']
        lines.append(f'{LABELS[name]}: longer refit alone (25/100 to 25/200), {refit_gain:+.6f} dB; '
                     f'longer search at fixed 200 refit, {value["longer_search_gain_db"]:+.6f} dB '
                     f'{interval(value["longer_search_ci95_db"])}; total 25/100 to 100/200 gain, '
                     f'{value["total_budget_gain_db"]:+.6f} dB {interval(value["total_budget_ci95_db"])}.')
        lines.append('  Longer-search interpretation: ' + direction(value['longer_search_ci95_db'],
                     'this subset supports improvement from the larger candidate budget',
                     'this subset supports worse NMSE despite the larger candidate budget') + '.')
    lines += ['Mean changes and rank-change fractions diagnose sensitivity to computation and selection; they do not prove convergence or global optimality.',
              'No main estimator is retuned and no winning budget is selected. This subset does not establish a full 153-setting ranking for 100/200 variants.',
              'This diagnostic contains NMSE, not new BER or separately measured 100/200 latency.']
    return lines


def negative_lines(summary):
    block = summary['regions']['negative']
    lines = ['', 'REQUESTED NEGATIVE-SNR RANGE EXTENSION: -10 AND -5 dB',
             'The separately frozen extension adds 18 settings and 2,304 SNR cases on the same 1,152 physical anchors. It adds no independent channels.',
             'The displayed augmented grid has 171 settings and 21,888 SNR cases. Original 153-setting primary tests, regional definitions and pooled summaries remain unchanged.',
             'All estimator settings, rank-search budgets, checkpoints and receiver lookup/clamping rules remain fixed. No retraining or test-driven adjustment is introduced.',
             'The following negative-only results use descriptive paired 95% intervals. No extra runtime claim is made for the added SNRs.',
             'Method | NMSE (dB) | gain over GDAP (dB), 95% interval | BER (%) | BER reduction (percentage points), 95% interval']
    for name, label in LABELS.items():
        value, contrast = block['methods'][name], block['contrasts'][name]
        lines.append(f'{label} | {value["mean_setting_nmse_db"]:.6f} | '
                     f'{contrast["gain_over_gdap_db"]:+.6f} {interval(contrast["ci95_db"])} | '
                     f'{100*value["ber"]:.6f} | {contrast["ber_reduction_percentage_points"]:+.6f} '
                     f'{interval(contrast["ber_reduction_ci95_pp"])}')
    lines += ['Use gdap_receiver_nmse_extended_ordinary first to inspect -10 to 20 dB, then gdap_receiver_nmse_extended_full for -10 to 60 dB.',
              'Shading identifies the added negative-SNR range. NMSE curves average condition-level dB scores over the three path regimes; BER curves average their BER values.',
              'The known-channel reference appears only in BER plots. Downward triangles at 1e-6 identify zero observed errors; this display level is neither a BER estimate nor a confidence bound.',
              'The frozen recovery policy below the original SNR grid is evaluated as implemented. This requested range extension is descriptive evidence, not a replacement for the prespecified primary comparison.']
    return lines


def report_text(summary, protocol, audit, timing, long_summary, scope, negative):
    metrics = summary['regions']['all']['methods']
    lines = ['GDAP COMPARISON: AFFINE, NOISY MULTIUSER RYDBERG MODEL', '',
      'Completed audited paired comparison. This replays the existing test bank; it is not a new independent confirmation of the previously developed receiver.',
      'Start with gdap_receiver_nmse_extended_ordinary.png (-10 to 20 dB), then gdap_receiver_nmse_extended_full.png (-10 to 60 dB). Both are supplied as PDF and SVG too.',
      'Main grid: N=32, K=3, P=30; references 5/12/20 dB; paths 2, 4, random 3-7; 17 SNR values from 0 to 60 dB.',
      '128 channels per reference/path group; 1,152 independent channels; 19,584 coupled SNR cases.',
      'All methods are evaluated on the same channels and receive the same pilot observations, pilots, known reference and noise variance. BER uses the same data observations and detector.',
      'GDAP/Fast GDAP are affine/per-user adaptations of Zhang, Chen and Wei (ISIT 2025), not reproductions of their noiseless MATLAB setting.',
      'Paper: https://doi.org/10.1109/ISIT63088.2025.11195637',
      'Original code: https://github.com/Aragornll-Zhang/spec_sparse_pr/tree/'+protocol['authors_code_commit'], '',
      'MATCHED CLASSICAL SETTINGS',
      'Common reference-aware spectral initializer. First 21 pilots fit; last 9 select rank 1-16 separately per method using withheld Rician NLL.',
      '25 updates per rank candidate; restart on all 30 pilots; 100 final updates. GDAP, Fast GDAP and HS1 use one Hankel sweep; HS4 retains four as a separate control.',
      'GDAP retains amplitude least squares and unprojected backtracking. Initial step NP/||S||_2^2 accounts for structured sensing-operator scale.',
      'Each user has a separate spatial Hankel lift. The reference stays inside the magnitude. Channel truth and true path count never enter estimation or rank selection.',
      'Fast GDAP uses previous rank-r factors for tangent projection; the small-pencil implementation uses an explicit tangent projection when a 2r-column reduced factorization is unsuitable.',
      'Learned checkpoints/policy remain frozen, including their own 10-stage schedules. Neural fits average metrics, not channel estimates.',
      'Problem settings, input information and hard-rank budgets are matched; intrinsic algorithm operations and pretrained-model histories are not made artificially identical.', '',
      'ALL 153 SETTINGS: PRIMARY 100-UPDATE CLASSICAL RESULTS',
      'Method | NMSE (dB) | pooled linear NMSE | BER (%) | severe NMSE >1 (%) | gain over GDAP (dB)']
    for name, label in LABELS.items():
        value = metrics[name]
        gain = summary['regions']['all']['contrasts'][name]['gain_over_gdap_db']
        lines.append(f'{label} | {value["mean_setting_nmse_db"]:.6f} | {value["pooled_linear_nmse"]:.9g} | '
                     f'{100*value["ber"]:.6f} | {100*value["severe_rate"]:.4f} | {gain:+.6f}')
    lines += region_lines(summary) + negative_lines(negative) + timing_lines(timing) + long_search_lines(long_summary, scope)
    lines += ['', 'HOW TO READ THE EVIDENCE AND LIMIT THE PAPER CLAIM',
      'Mean condition-level dB NMSE, pooled linear error and BER weight errors differently. 108 of 153 settings are above 20 dB; ordinary-SNR and target-region findings must accompany the overall average.',
      'The 20,000 paired bootstrap samples resample physical anchors within nine reference/path blocks, with weights shared across SNR, methods and fits. Intervals are conditional on this simulation population and frozen models.',
      'A positive adjusted interval supports that paired comparison on this grid; it does not establish universal superiority, hardware robustness or generalization to untested pilot/channel distributions.',
      'HS1 versus GDAP matches one-sweep structure and rank-selection access. It compares complete measurement updates: likelihood, optimizer and preconditioning differ. It is not a loss-only causal ablation.',
      'A gain over adapted GDAP does not establish invention of Hankel phase retrieval or that learning tau or beta is new generally. The manuscript must still cite GDAP/Fast GDAP as close prior work.',
      'The narrower empirical contribution is the Rician/affine receiver with learned smooth Hankel filtering and a frozen recovery policy, evaluated under this matched model. Novelty claims require the prior-work comparison; performance claims must follow regional NMSE, BER and complete-runtime evidence.',
      'A weak 25/100 GDAP result must be considered alongside 25/200 and the six-cell 100/200 diagnostic. Neither longer budget proves convergence; the diagnostic does not replace the complete-grid benchmark.',
      'Zero observed BER does not imply zero population BER. Equal iterations do not mean equal computation. A percentile runtime is not a hard deadline.',
      'No main-grid case, method or candidate rank was removed because of poor accuracy. Recorded line-search failures remain in all metrics and are disclosed below.',
      'These main-grid failure counters include candidate search and the full computed 200-update trajectory, including the secondary accuracy snapshot. They are not isolated counters for the primary 100-update return.']
    for name in protocol['control_methods']:
        value = audit['method_diagnostics'][name]
        lines.append(f'{LABELS[name]}: line-search failure events={value["line_search_failures"]}; '
                     f'condition-cases with an event={value["worlds_with_failure"]}; '
                     f'computed candidate+refit updates={value["updates"]}.')
    lines += ['', 'FIGURES AND PAPER REPLACEMENTS',
      'gdap_receiver_nmse: learned/classical/complete-receiver accuracy.',
      'gdap_classical_nmse: GDAP, Fast GDAP, one/four-sweep Rician HS-GS and unstructured EM.',
      'gdap_receiver_ber and gdap_receiver_ber_full: identical-detector BER over 0-30 and 0-60 dB.',
      'gdap_paired_gains: differences from GDAP with paired intervals.',
      'gdap_iteration_sensitivity: full-grid 100 versus 200 refit updates, retaining 25-step rank selection.',
      'gdap_accuracy_runtime: current-host complete inference p90 versus accuracy.',
      'gdap_long_search: six-cell 25/100, 25/200 and 100/200 diagnostic.',
      'gdap_receiver_nmse_extended_ordinary and gdap_receiver_nmse_extended_full: expanded -10 to 20 dB and full -10 to 60 dB views.',
      'gdap_receiver_ber_extended_ordinary and gdap_receiver_ber_extended_full: matching negative-SNR-inclusive BER views.',
      'updated_paper_figures uses the extended curves for replacement NMSE/BER figures and retains explicitly named original-range copies. Accuracy-runtime remains the original timed grid. Paper source/PDF and synced originals are untouched.',
      'Historical array, rank, URformer and training figures remain separate; their original experiments were not silently changed.', '',
      'REPRODUCTION FROM THE ISOLATED ARCHIVE CHECKOUT',
      'Archive commit: '+protocol['archive_commit'],
      'The original experiment source and verified checkpoints at that commit are required. The ZIP includes added comparison code/tests, not all historical raw data or trained weights.',
      'Recorded estimator checks (the audit also verifies the supplied test record against source hashes):',
      '  python -m pytest -q tests/test_gdap_algorithms.py tests/test_gdap_controls.py',
      'Main protocol and execution:',
      '  python -m gdap_comparison.run --stage freeze --snapshots 200',
      '  python -m gdap_comparison.execute --workers 6',
      'Secondary diagnostic (freeze before running):',
      '  python -m gdap_comparison.long_search --stage freeze',
      '  python -m gdap_comparison.long_search --stage run',
      'Requested negative-SNR extension (same parent anchors and frozen estimator settings):',
      '  python -m gdap_comparison.extension --stage freeze',
      '  python -m gdap_comparison.extension --stage run',
      'Reports after both runs complete:',
      '  python -m gdap_comparison.report',
      '  python -m gdap_comparison.timing_report',
      '  python -m gdap_comparison.long_search --stage report',
      '  python -m gdap_comparison.long_search_figures',
      '  python -m gdap_comparison.extension --stage report',
      '  python -m gdap_comparison.extended_figures',
      '  python -m gdap_comparison.audit --require-report',
      '  python -m gdap_comparison.audit_negative',
      '  python -m gdap_comparison.finish --export /absolute/output/directory',
      'The supplied longer-search audit is a recorded independent verification, not the output of a packaged audit command. A fresh reproduction needs its own independent verification record with matching scope/protocol/summary/figure hashes before final packaging.',
      'Finalize the main audit before the negative-SNR audit; changing the main audit afterward invalidates that recorded binding and requires the negative-SNR audit again.',
      'The main manager runs two serial timing windows after its accuracy/BER workers finish. Run secondary studies before those windows or after both windows so timing remains isolated.',
      'Frozen result directories resume only with identical source/checkpoint/protocol hashes. Changed settings require a distinct output directory.',
      'Evidence includes protocols, source/checkpoint hashes, environment, 26-test record, audit, main/secondary tables, raw timing windows and export checksums.']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--long-out', type=Path, default=LONG_OUT)
    parser.add_argument('--negative-out', type=Path, default=NEGATIVE_OUT)
    parser.add_argument('--export', type=Path, required=True)
    args = parser.parse_args()
    summary, protocol, audit, timing, long_summary, scope, negative = preflight(args.out, args.long_out, args.negative_out)
    target = args.export
    target.mkdir(parents=True, exist_ok=True)
    payload = set()
    def copy(source, relative=None):
        source = Path(source)
        destination = target / (relative if relative is not None else source.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        require(sha(source) == sha(destination), f'Copy checksum mismatch: {source.name}')
        payload.add(destination.relative_to(target))
    for folder in (args.out/'figures', args.long_out/'figures', args.negative_out/'figures'):
        for source in sorted(folder.iterdir()):
            if source.is_file():
                copy(source)
    for name in ('comparison_summary.json','comparison_table.csv','timing_summary.json','accuracy_runtime_table.csv',
                 'timing_window1.json','timing_window2.json','protocol.json','audit.json','audit_curve_values.json','unit_test_record.json'):
        copy(args.out/name)
    for name in ('long_search_scope.json','long_search_summary.json','long_search_table.csv',
                 'long_search_audit.json','long_search_figure_validation.json'):
        copy(args.long_out/name)
    copy(args.long_out/'protocol.json', 'long_search_protocol.json')
    for name in ('negative_snr_summary.json', 'negative_snr_table.csv', 'audit_negative.json'):
        copy(args.negative_out/name)
    copy(args.negative_out/'protocol.json', 'negative_snr_protocol.json')
    aliases = {
        args.out / 'figures': {
            'gdap_receiver_nmse': 'reliability_nmse_original_0_to60',
            'gdap_receiver_ber': 'reliability_ber_original_0_to30',
            'gdap_receiver_ber_full': 'reliability_ber_original_0_to60',
            'gdap_accuracy_runtime': 'gdap_accuracy_runtime'},
        args.negative_out / 'figures': {
            'gdap_receiver_nmse_extended_full': 'reliability_nmse',
            'gdap_receiver_nmse_extended_ordinary': 'reliability_nmse_ordinary',
            'gdap_receiver_ber_extended_ordinary': 'reliability_ber',
            'gdap_receiver_ber_extended_full': 'reliability_ber_full'}}
    for folder, names in aliases.items():
        for original, replacement in names.items():
            for extension in ('pdf','png','svg'):
                copy(folder/f'{original}.{extension}', Path('updated_paper_figures')/f'{replacement}.{extension}')
    report = target/'comparison_report.txt'
    report.write_text(report_text(summary, protocol, audit, timing, long_summary, scope, negative))
    payload.add(report.relative_to(target))
    code_files = [(path,Path('code/gdap_comparison')/path.name) for path in sorted((ROOT/'gdap_comparison').glob('*.py'))]
    code_files += [(path,Path('code/gdap_comparison')/path.name) for path in sorted((ROOT/'gdap_comparison').glob('*LICENSE*'))]
    code_files += [(path,Path('code/tests')/path.name) for path in sorted((ROOT/'tests').glob('test_gdap*.py'))]
    code_manifest = {str(relative):sha(source) for source,relative in code_files}
    (target/'source_code_hashes.json').write_text(json.dumps(code_manifest,indent=2)+'\n')
    payload.add(Path('source_code_hashes.json'))
    manifest = {str(relative):sha(target/relative) for relative in sorted(payload)}
    (target/'SHA256SUMS.json').write_text(json.dumps(manifest,indent=2)+'\n')
    payload.add(Path('SHA256SUMS.json'))
    package = target/'GDAP_Comparison_Plots_And_Evidence.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(payload):
            archive.write(target/relative,str(relative))
        for source,relative in code_files:
            archive.write(source,str(relative))
    with zipfile.ZipFile(package) as archive:
        require(archive.read('SHA256SUMS.json') == (target/'SHA256SUMS.json').read_bytes(),
                'ZIP checksum manifest differs from the exported manifest')
        for relative,expected in {**manifest,**code_manifest}.items():
            require(hashlib.sha256(archive.read(relative)).hexdigest()==expected, f'ZIP checksum mismatch:{relative}')
    print(json.dumps(dict(status='complete',export=str(target),package=str(package),
                          main_cells=len(summary['cells']),secondary_cells=len(long_summary['cells']),
                          negative_cells=len(negative['cells']),augmented_cells=171,
                          payload_files=len(payload),source_files=len(code_files))))


if __name__ == '__main__':
    main()
