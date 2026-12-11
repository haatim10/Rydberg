"""Independent completeness/provenance audit of the frozen GDAP campaign.

Run after accuracy, BER and timing workers have finished.  This reads saved
estimates rather than rerunning estimators.  It independently recomputes error
numerators, aggregation and shared simulated observations, and checks every
method's binding to the same observation file.  A diagnostic solver failure is
reported and retained; it is not removed to make the audit pass.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'results/gdap_comparison_20261102'
ARCHIVE = ROOT / 'results/tcom_reliability_20261021'


def read_json(path):
    return json.loads(Path(path).read_text())


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix=path.name,
                                     suffix='.tmp', delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        temporary = stream.name
    os.replace(temporary, path)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, atol=1e-11, rtol=1e-11):
    require(np.allclose(actual, expected, atol=atol, rtol=rtol), message)


def equal(actual, expected, message):
    require(np.array_equal(actual, expected), message)


def cell_label(regime, reference, snr):
    return f'{regime}_rsr{reference:g}_snr{snr:g}'


def region_member(region, reference, snr):
    return {'all': True, 'ordinary': snr <= 20,
            'weak_target': reference == 5 and snr > 30, 'high': snr >= 40}[region]


def data_observation_hash(obs, regime, reference, protocol):
    """Independent transcription of shared64-vector QPSK data generation."""
    bit_pairs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=int)
    alphabet = ((1 - 2 * bit_pairs[:, 0]) + 1j * (1 - 2 * bit_pairs[:, 1])) / np.sqrt(2)
    indices = np.array(list(product(range(4), repeat=protocol['K'])), dtype=int)
    symbols = alphabet[indices]
    regime_number = [item[0] for item in protocol['regimes']].index(regime)
    reference_number = protocol['rsrs'].index(reference)
    data = []
    for i, local in enumerate(obs['local_indices']):
        rng = np.random.default_rng(np.random.SeedSequence([
            protocol['data_seed'], regime_number, reference_number, int(local)]))
        noise = (rng.standard_normal((protocol['N'], 64)) +
                 1j * rng.standard_normal((protocol['N'], 64))) / np.sqrt(2)
        observed = np.abs(obs['truth_g'][i] @ symbols.T + obs['b'][i, :, :1] +
                          np.sqrt(obs['sigma2'][i]) * noise)
        data.append(observed)
    return hashlib.sha256(np.stack(data).tobytes()).hexdigest()


def inspect_plot_arrays(summary, independent_rows):
    """Exercise actual curve construction in memory; intercept all saving.

    This verifies plotted values/zero encoding against independently scored
    raw estimates, without modifying any published figure.
    """
    from . import report
    import matplotlib.pyplot as plt
    original_save = report.savefig
    checked = []
    try:
        calls = [('gdap_receiver_nmse', 'nmse_db', report.MAIN, 60),
                 ('gdap_receiver_nmse_ordinary', 'nmse_db', report.MAIN, 20),
                 ('gdap_classical_nmse', 'nmse_db', ['gdap', 'fast_gdap', 'hs1', 'hs4', 'em100'], 60),
                 ('gdap_receiver_ber', 'ber', report.MAIN+['perfect_csi'], 30),
                 ('gdap_receiver_ber_full', 'ber', report.MAIN+['perfect_csi'], 60)]
        for figure_name, metric, methods, maximum in calls:
            def intercept(figure, target):
                require(len(figure.axes) == 3, 'Curve panel count mismatch')
                for axis, reference in zip(figure.axes, (5., 12., 20.)):
                    subset = [r for r in independent_rows if r['rsr'] == reference and r['snr'] <= maximum]
                    snrs = sorted({r['snr'] for r in subset})
                    require(len(axis.lines) == len(methods), 'Curve count mismatch')
                    for line, method in zip(axis.lines, methods):
                        expected = np.array([np.mean([r['methods'][method][metric] for r in subset if r['snr'] == snr])
                                             for snr in snrs])
                        plotted = np.asarray(line.get_ydata())
                        equal(line.get_xdata(), snrs, 'Plotted SNR grid mismatch')
                        require(line.get_label() == report.LABELS[method], 'Method legend mismatch')
                        if metric == 'ber':
                            equal(np.isnan(plotted), expected == 0, 'Zero BER incorrectly encoded')
                            close(np.nan_to_num(plotted), expected, 'BER curve differs from raw counts', atol=1e-14, rtol=1e-12)
                        else:
                            close(plotted, expected, 'NMSE curve aggregation differs from raw estimates', atol=1e-10, rtol=1e-12)
                        checked.append(dict(figure=figure_name, reference=reference, method=method,
                                            points=len(snrs), metric=metric))
                plt.close(figure)
            report.savefig = intercept
            report.curves(summary, Path(figure_name), metric=metric, methods=methods, maximum=maximum)
    finally:
        report.savefig = original_save
        plt.close('all')
    return dict(passed=True, lines=len(checked), details=checked,
                scope='Actual report curve artists rebuilt in memory; no existing figure was overwritten')


def audit(out=DEFAULT_OUT, *, export=None, require_report=False):
    out = Path(out)
    started = time.time()
    failures, checks, cell_checks, file_hashes = [], {}, [], {}

    def hashed(path):
        path = Path(path)
        key = str(path.resolve())
        if key not in file_hashes:
            file_hashes[key] = digest(path)
        return file_hashes[key]

    def check(name, function):
        try:
            checks[name] = function()
        except Exception as exc:
            failures.append(dict(check=name, error=f'{type(exc).__name__}: {exc}'))
            checks[name] = dict(passed=False)

    protocol_path = out / 'protocol.json'
    protocol = read_json(protocol_path)
    protocol_hash = hashed(protocol_path)
    count, n, k, p = (int(protocol[key]) for key in ('count', 'N', 'K', 'P'))
    cells = [(regime, reference, snr) for regime, _ in protocol['regimes']
             for reference in protocol['rsrs'] for snr in protocol['snrs']]
    expected_stems = {cell_label(*cell) for cell in cells}
    replay_names = list(protocol['replay_methods'])
    control_names = list(protocol['control_methods'])
    control_variants = {method: [method] + [f'{method}_{steps}' for steps in protocol['snapshots']
                        if steps != protocol['final_steps']] for method in control_names}
    all_names = replay_names + [name for method in control_names for name in control_variants[method]]
    grouped_names = list(protocol['groups'])
    require(len(all_names) == len(set(all_names)), 'Duplicate frozen method names')
    old_summary = read_json(ARCHIVE / 'nmse_summary.json')
    old_nmse = {row['cell']: row for row in old_summary['cells']}
    old_ber_rows = read_json(ARCHIVE / 'ber/summary.json')['cells']
    old_ber = {(row['regime'], row['rsr_db'], row['snr_db'], row['method']): row
               for row in old_ber_rows}

    def verify_frozen():
        original = read_json(ARCHIVE / 'protocol.json')
        policy = read_json(ARCHIVE / 'policy.json')
        require(protocol['archived_protocol_sha256'] == hashed(ARCHIVE / 'protocol.json'),
                'Archived protocol changed')
        require(protocol['archived_policy_sha256'] == hashed(ARCHIVE / 'policy.json'),
                'Archived policy changed')
        require(protocol['archived_summary_sha256'] == hashed(ARCHIVE / 'nmse_summary.json'),
                'Archived NMSE summary changed')
        categories = {}
        for category in ('source_hashes', 'checkpoint_hashes', 'implementation_hashes'):
            if category != 'implementation_hashes':
                require(protocol[category] == original[category], f'Archive {category} differs')
            for name, expected in protocol[category].items():
                require(hashed(ROOT / name) == expected, f'Hash mismatch: {name}')
            categories[category] = len(protocol[category])
        require(policy['protocol_sha256'] == hashed(ARCHIVE / 'protocol.json'), 'Policy binding mismatch')
        for name, expected in policy['selection_evidence'].items():
            require(hashed(ARCHIVE / name) == expected, f'Policy evidence mismatch: {name}')
        return dict(passed=True, counts=categories, original_policy_evidence_checked=True)

    def verify_test_record():
        record = read_json(out / 'unit_test_record.json')
        require(record['status'] == 'passed' and record['test_count'] >= 26, 'Unit tests not passed')
        for name, expected in record['source_hashes'].items():
            require(hashed(ROOT / name) == expected, f'Tested source changed: {name}')
            if name in protocol['implementation_hashes']:
                require(protocol['implementation_hashes'][name] == expected, 'Test/protocol source mismatch')
        return dict(passed=True, test_count=record['test_count'], command=record['command'],
                    evidence=record['evidence'], record_sha256=hashed(out / 'unit_test_record.json'))

    def verify_inventory():
        require(len(cells) == 153 and count == 128 and (n, k, p) == (32, 3, 30),
                'Not the complete prespecified153-setting128-anchor comparison')
        inventories = {}
        for relative in ['observations', 'replay', 'ber'] + [f'controls/{m}' for m in control_names]:
            stems = {path.stem for path in (out / relative).glob('*.npz')}
            missing, unexpected = sorted(expected_stems - stems), sorted(stems - expected_stems)
            inventories[relative] = dict(count=len(stems), missing=missing, unexpected=unexpected)
            require(not missing and not unexpected, f'{relative}: missing={missing}, unexpected={unexpected}')
        expected_anchors = {f'{regime}_rsr{ref:g}' for regime, _ in protocol['regimes'] for ref in protocol['rsrs']}
        anchors = {path.stem for path in (out / 'anchors').glob('*.npz')}
        require(anchors == expected_anchors, 'Anchor inventory mismatch')
        return dict(passed=True, inventories=inventories, anchors=len(anchors),
                    independent_anchors=len(anchors)*count, condition_cases=len(cells)*count)

    check('frozen_sources', verify_frozen)
    check('unit_tests', verify_test_record)
    check('complete_inventory', verify_inventory)

    anchor_cache = {}
    rows = []
    counter_totals = {name: dict(line_search_failures=0, worlds_with_failure=0,
                               objective_evaluations=0, updates=0) for name in control_names}

    def inspect_cell(regime, reference, snr):
        name = cell_label(regime, reference, snr)
        observation_path = out / 'observations' / f'{name}.npz'
        obs = read_npz(observation_path)
        observation_hash = hashed(observation_path)
        require(str(obs['protocol_sha256']) == protocol_hash, 'Observation protocol mismatch')
        require(obs['z'].shape == (count, n, p) and obs['s'].shape == (count, k, p), 'Observation shapes')
        require(obs['b'].shape == obs['z'].shape and obs['sigma2'].shape == (count,), 'Reference/noise shapes')
        require(obs['z'].dtype == np.float64 and obs['s'].dtype == obs['b'].dtype == np.complex128,
                'Observation precision mismatch')
        require(np.all(obs['z'] >= 0) and np.all(obs['sigma2'] > 0), 'Invalid observation/noise values')
        for field in ('z', 's', 'b', 'sigma2', 'truth_g', 'truth_energy'):
            require(np.isfinite(obs[field]).all(), f'Nonfinite observation field {field}')
        equal(obs['local_indices'], np.arange(count), 'Local indices mismatch')
        offset = {'L2': 100000, 'L4': 200000, 'random3to7': 0}[regime]
        equal(obs['indices'], np.arange(count) + offset, 'Physical index mapping mismatch')
        require(str(obs['regime']) == regime and float(obs['rsr']) == reference and float(obs['snr']) == snr,
                'Observation cell metadata mismatch')
        anchor_name = f'{regime}_rsr{reference:g}'
        anchor_path = out / 'anchors' / f'{anchor_name}.npz'
        if anchor_name not in anchor_cache:
            anchor_cache[anchor_name] = read_npz(anchor_path)
        anchor = anchor_cache[anchor_name]
        require(str(obs['anchor_sha256']) == hashed(anchor_path), 'Anchor checksum mismatch')
        require(str(anchor['comparison_protocol_sha256']) == protocol_hash, 'Anchor protocol mismatch')
        equal(obs['truth_g'], anchor['g'], 'Truth changed across shared anchor')
        for field in ('s', 'b'):
            equal(obs[field], anchor[field][..., :p], f'{field} differs from anchor input')
        snr_index = np.flatnonzero(anchor['snrs'] == snr)
        require(len(snr_index) == 1, 'SNR missing/duplicate in anchor')
        equal(obs['z'], anchor['z_by_snr'][snr_index[0], ..., :p], 'Magnitude observation mismatch')
        close(obs['sigma2'], k * 10**(-snr/10), 'Complex noise convention mismatch', atol=0, rtol=1e-13)
        rebuilt = np.abs(obs['truth_g'] @ obs['s'] + obs['b'] +
                         np.sqrt(obs['sigma2'])[:, None, None] * anchor['unit_noise'][..., :p])
        close(rebuilt, obs['z'], 'Magnitude/affine/noise placement mismatch', atol=2e-12, rtol=2e-12)
        truth_energy = np.sum(np.abs(obs['truth_g'])**2, axis=(-2, -1))
        equal(truth_energy, obs['truth_energy'], 'Truth energy mismatch')
        require(np.all(truth_energy > 0), 'Zero channel energy')
        paths = [('replay', out / 'replay' / f'{name}.npz', replay_names)]
        paths += [(method, out / 'controls' / method / f'{name}.npz', control_variants[method])
                  for method in control_names]
        method_values, predictions, prediction_hashes = {}, {}, {}
        maximum_error_difference, parity_counts = 0., 0
        for family, path, expected_names in paths:
            saved = read_npz(path)
            actual_names = list(map(str, saved['method_names']))
            require(actual_names == expected_names, f'{family}: method order/snapshot labels mismatch')
            require(saved['estimates'].shape == (len(expected_names), count, n, k), f'{family}: estimate shape')
            require(saved['estimates'].dtype == np.complex128, f'{family}: inference precision')
            require(str(saved['protocol_sha256']) == protocol_hash, f'{family}: protocol mismatch')
            require(str(saved['observation_sha256']) == observation_hash, f'{family}: unequal observations')
            for field in ('indices', 'local_indices', 'truth_energy'):
                equal(saved[field], obs[field], f'{family}: {field} mismatch')
            require(np.isfinite(saved['estimates']).all(), f'{family}: nonfinite estimates omitted/retained')
            errors = np.sum(np.abs(saved['estimates'] - obs['truth_g'][None])**2, axis=(-2, -1))
            require(saved['errors'].shape == errors.shape, f'{family}: error shape')
            require(np.isfinite(errors).all() and np.isfinite(saved['errors']).all(),
                    f'{family}: nonfinite error numerators')
            close(errors, saved['errors'], f'{family}: stored squared errors wrong', atol=1e-12, rtol=1e-12)
            maximum_error_difference = max(maximum_error_difference, float(np.max(np.abs(errors - saved['errors']))))
            prediction_hashes[str(path.relative_to(out))] = hashed(path)
            ledger = read_json(path.with_suffix('.json'))
            require(ledger['source_sha256'] == hashed(path), f'{family}: ledger checksum mismatch')
            for index, method in enumerate(actual_names):
                predictions[method] = saved['estimates'][index]
                nmse_db = float(10*np.log10(max(errors[index].sum(), 1e-300)/truth_energy.sum()))
                method_values[method] = dict(nmse_db=nmse_db, error_sum=float(errors[index].sum()),
                                            energy_sum=float(truth_energy.sum()),
                                            severe_rate=float(np.mean(errors[index]/truth_energy > 1)))
                if family == 'replay' and method in old_nmse[name]['methods']:
                    expected = old_nmse[name]['methods'][method]['nmse_db']
                    close(nmse_db, expected, f'Archived NMSE mismatch: {method}', atol=1e-8, rtol=0)
                    recorded = ledger['parity'][method]
                    close(recorded['actual_db'], nmse_db, 'Recorded NMSE parity actual wrong', atol=1e-10, rtol=0)
                    close(recorded['expected_db'], expected, 'Recorded NMSE parity expected wrong', atol=1e-10, rtol=0)
                    parity_counts += 1
            if family in control_names:
                diagnostic = ledger['diagnostics']
                require(diagnostic['method'] == family, 'Control diagnostic family mismatch')
                require(diagnostic['selection'] == 'rician', 'Primary rank score is not Rician')
                require(diagnostic['selection_steps'] == protocol['selection_steps'], 'Candidate budget changed')
                require(diagnostic['final_steps'] == protocol['final_steps'], 'Final budget changed')
                computed = max([protocol['final_steps']] + protocol['snapshots'])
                require(diagnostic['computed_steps'] == computed, 'Longer refit budget changed')
                equal(diagnostic['fit_columns'], np.arange(21), 'Fitting split mismatch')
                equal(diagnostic['validation_columns'], np.arange(21, 30), 'Validation split mismatch')
                ranks = np.asarray(diagnostic['rank'])
                amplitude_ranks = np.asarray(diagnostic['amp_rank'])
                scores = np.asarray(diagnostic['scores'])
                amplitude_scores = np.asarray(diagnostic['amplitude_scores'])
                require(scores.shape == amplitude_scores.shape == (count, 16), 'Candidate score shape')
                require(np.isfinite(scores).all() and np.isfinite(amplitude_scores).all(), 'Nonfinite candidate scores')
                require(ranks.shape == amplitude_ranks.shape == (count,), 'Selected rank shape')
                require(np.all((ranks >= 1) & (ranks <= 16)), 'Rank outside1..16')
                equal(ranks, 1+scores.argmin(1), 'Wrong Rician rank selection')
                equal(amplitude_ranks, 1+amplitude_scores.argmin(1), 'Wrong amplitude diagnostic rank')
                equal(ranks, saved['rank'], 'Saved rank differs from diagnostic')
                equal(amplitude_ranks, saved['amplitude_selected_rank'], 'Saved amplitude rank mismatch')
                equal(diagnostic['iterations'], np.full(count, computed), 'Final iteration accounting')
                equal(diagnostic['selection_iterations_per_world'], np.full(count, 16*protocol['selection_steps']),
                      'Candidate iteration accounting')
                equal(diagnostic['total_update_count'], np.full(count, 16*protocol['selection_steps']+computed),
                      'Total iteration accounting')
                for key in ('line_search_failures', 'objective_evaluations', 'total_update_count'):
                    values = np.asarray(diagnostic[key])
                    require(values.shape == (count,) and np.all(values >= 0), f'{key}: invalid count')
                    require(np.all(values == np.floor(values)), f'{key}: noninteger count')
                failed = np.asarray(diagnostic['line_search_failures'])
                counter_totals[family]['line_search_failures'] += int(failed.sum())
                counter_totals[family]['worlds_with_failure'] += int(np.count_nonzero(failed))
                counter_totals[family]['objective_evaluations'] += int(np.sum(diagnostic['objective_evaluations']))
                counter_totals[family]['updates'] += int(np.sum(diagnostic['total_update_count']))
        ber_path = out / 'ber' / f'{name}.npz'
        ber = read_npz(ber_path)
        ledger = read_json(ber_path.with_suffix('.json'))
        expected_ber_names = ['perfect_csi'] + all_names
        equal(ber['method_names'], expected_ber_names, 'BER method order mismatch')
        require(str(ber['protocol_sha256']) == protocol_hash, 'BER protocol mismatch')
        require(str(ber['observation_sha256']) == observation_hash, 'BER observation mismatch')
        require(ledger['prediction_hashes'] == prediction_hashes, 'BER prediction hash mismatch')
        require(ledger['source_sha256'] == hashed(ber_path), 'BER ledger checksum mismatch')
        require(ledger['data_sha256'] == data_observation_hash(obs, regime, reference, protocol), 'BER data realization mismatch')
        for field in ('indices', 'local_indices'):
            equal(ber[field], obs[field], f'BER {field} mismatch')
        equal(ber['bits_per_user'], np.full((count, k), 128), 'BER denominator mismatch')
        errors = ber['errors_per_user']
        require(errors.shape == (len(expected_ber_names), count, k), 'BER count shape')
        require(np.issubdtype(errors.dtype, np.integer) and np.all((errors >= 0) & (errors <= 128)), 'Invalid BER counts')
        predictions['perfect_csi'] = obs['truth_g']
        archived_ber_checks = 0
        for index, method in enumerate(expected_ber_names):
            if method not in method_values:
                method_values[method] = {}
            method_values[method]['ber'] = float(errors[index].sum()/(count*k*128))
            duplicate = str(ber['duplicate_of'][index])
            if duplicate:
                require(duplicate in expected_ber_names[:index], 'Invalid BER reuse direction')
                equal(predictions[method], predictions[duplicate], 'BER reused nonidentical channel estimates')
                equal(errors[index], errors[expected_ber_names.index(duplicate)], 'BER duplicate counts mismatch')
            key = (regime, reference, snr, method)
            if key in old_ber:
                expected = int(old_ber[key]['bit_errors'])
                require(int(errors[index].sum()) == expected, f'Archived BER mismatch: {method}')
                recorded = ledger['archived_ber_parity'][method]
                require(recorded['actual_errors'] == recorded['expected_errors'] == expected, 'Recorded BER parity wrong')
                archived_ber_checks += 1
        for group, members in protocol['groups'].items():
            method_values[group] = {metric: float(np.mean([method_values[m][metric] for m in members]))
                                   for metric in ('nmse_db', 'severe_rate', 'ber', 'error_sum', 'energy_sum')}
        rows.append(dict(cell=name, regime=regime, rsr=reference, snr=snr, count=count, methods=method_values))
        return dict(cell=name, passed=True, methods=len(all_names), observations_sha256=observation_hash,
                    maximum_error_numerator_difference=maximum_error_difference,
                    archived_nmse_checks=parity_counts, archived_ber_checks=archived_ber_checks,
                    full_case_count=count, shared_data_regenerated=True)

    for regime, reference, snr in cells:
        name = cell_label(regime, reference, snr)
        try:
            cell_checks.append(inspect_cell(regime, reference, snr))
        except Exception as exc:
            failures.append(dict(check=f'cell:{name}', error=f'{type(exc).__name__}: {exc}'))
            cell_checks.append(dict(cell=name, passed=False))

    def verify_timing():
        windows = []
        method_names = replay_names + control_names
        for window in (1, 2):
            path = out / f'timing_window{window}.json'
            data = read_json(path)
            require(data['protocol_sha256'] == protocol_hash, 'Timing protocol mismatch')
            require(data['complete_calls'] and data['batch_size'] == data['cpu_threads'] == 1,
                    'Timing boundaries or parallelism mismatch')
            require(data['methods'] == method_names and data['timing_count_per_cell'] == 3, 'Timing methods/count mismatch')
            start = 500 if window == 1 else 600
            expected = {(regime, reference, snr, index, method) for regime, reference, snr in cells
                        for index in range(start, start+3) for method in method_names}
            actual = [(r['regime'], r['rsr'], r['snr'], r['index'], r['method']) for r in data['records']]
            require(len(actual) == len(set(actual)) and set(actual) == expected, 'Timing coverage/duplicates mismatch')
            values = np.array([r['ms'] for r in data['records']])
            require(np.isfinite(values).all() and np.all(values > 0), 'Invalid measured times')
            windows.append(dict(window=window, records=len(actual), source_sha256=hashed(path)))
        return dict(passed=True, windows=windows)

    check('complete_serial_timing', verify_timing)

    curve_values = {}
    if len(rows) == len(cells):
        for reference in protocol['rsrs']:
            for method in all_names + grouped_names + ['perfect_csi']:
                for metric in ('nmse_db', 'ber'):
                    if metric not in rows[0]['methods'][method]:
                        continue
                    values = []
                    for snr in protocol['snrs']:
                        subset = [r['methods'][method][metric] for r in rows if r['rsr'] == reference and r['snr'] == snr]
                        require(len(subset) == 3, 'Curve path-regime coverage mismatch')
                        values.append(float(np.mean(subset)))
                    curve_values[f'{method}/rsr{reference:g}/{metric}'] = values
        write_json(out / 'audit_curve_values.json', dict(protocol_sha256=protocol_hash,
                    snrs=protocol['snrs'], values=curve_values,
                    meaning='Independently recomputed means across three path regimes; neural curves average fit-level metrics, never channel estimates. Exact zeros retained.'))

    def verify_summary():
        path = out / 'comparison_summary.json'
        if not path.exists():
            require(not require_report, 'Complete report required but not present')
            return dict(passed=True, present=False, note='No report yet; audit covers raw results')
        summary = read_json(path)
        require(len(rows) == len(cells), 'Cannot validate complete summary with incomplete raw data')
        require(summary['status'] == 'complete' and summary['protocol_sha256'] == protocol_hash, 'Report status/protocol mismatch')
        require(summary['condition_cases'] == count*len(cells) and summary['independent_anchors'] == count*9,
                'Report sample count mismatch')
        require(summary['bootstrap'] == protocol['bootstrap_replicates'], 'Bootstrap replicate count mismatch')
        require(summary['methods'] == all_names + grouped_names, 'Report method order mismatch')
        reported_rows = {r['cell']: r for r in summary['cells']}
        require(set(reported_rows) == expected_stems, 'Report cell coverage mismatch')
        checks_count = 0
        for row in rows:
            recorded = reported_rows[row['cell']]
            for method, values in row['methods'].items():
                for metric in ('nmse_db', 'ber', 'severe_rate'):
                    if metric not in values:
                        continue
                    close(recorded['methods'][method][metric], values[metric],
                          f'Report {row["cell"]}/{method}/{metric} mismatch', atol=1e-10, rtol=1e-12)
                    checks_count += 1
        for region, block in summary['regions'].items():
            subset = [r for r in rows if region_member(region, r['rsr'], r['snr'])]
            require(block['cells'] == len(subset), f'Region {region} coverage mismatch')
            for method in all_names + grouped_names:
                values = block['methods'][method]
                mean_nmse = float(np.mean([r['methods'][method]['nmse_db'] for r in subset]))
                pooled = sum(r['methods'][method]['error_sum'] for r in subset) / sum(r['methods'][method]['energy_sum'] for r in subset)
                close(values['mean_setting_nmse_db'], mean_nmse, f'{region}/{method}: dB aggregation')
                close(values['pooled_linear_nmse'], pooled, f'{region}/{method}: pooled aggregation')
                for metric in ('ber', 'severe_rate'):
                    close(values[metric], np.mean([r['methods'][method][metric] for r in subset]),
                          f'{region}/{method}: {metric} aggregation')
                gain = np.mean([r['methods']['gdap']['nmse_db']-r['methods'][method]['nmse_db'] for r in subset])
                close(block['contrasts'][method]['gain_over_gdap_db'], gain, f'{region}/{method}: paired gain')
            for method in ('hs1', 'receiver_mean') if region == 'all' else ():
                contrast = block['contrasts'][method]
                require('familywise98_75_nmse_ci' in contrast and 'familywise98_75_ber_ci_pp' in contrast,
                        'Missing prespecified multiplicity-adjusted primary intervals')
        for relative, expected in summary['source_hashes'].items():
            require(hashed(out / relative) == expected, f'Report input changed: {relative}')
        required_figures = ('gdap_receiver_nmse', 'gdap_receiver_nmse_ordinary', 'gdap_classical_nmse', 'gdap_receiver_ber',
                            'gdap_receiver_ber_full', 'gdap_paired_gains', 'gdap_iteration_sensitivity')
        for name in required_figures:
            for extension in ('png', 'pdf', 'svg'):
                figure_path = out / 'figures' / f'{name}.{extension}'
                require(figure_path.is_file() and figure_path.stat().st_size > 0, f'Missing report figure: {figure_path.name}')
                hashed(figure_path)
        with (out / 'comparison_table.csv').open(newline='') as stream:
            for record in csv.DictReader(stream):
                values = summary['regions'][record['region']]['methods'][record['method']]
                contrast = summary['regions'][record['region']]['contrasts'][record['method']]
                for metric in ('mean_setting_nmse_db', 'pooled_linear_nmse', 'ber', 'severe_rate'):
                    close(float(record[metric]), values[metric], f'CSV {metric} mismatch')
                close(float(record['gain_over_gdap_db']), contrast['gain_over_gdap_db'], 'CSV paired gain mismatch')
        plot_check = inspect_plot_arrays(summary, rows)
        return dict(passed=True, present=True, independently_checked_cell_metrics=checks_count,
                    independent_curve_values_sha256=hashed(out / 'audit_curve_values.json'),
                    summary_sha256=hashed(path), plot_artist_validation=plot_check,
                    report_source_sha256=hashed(ROOT / 'gdap_comparison/report.py'),
                    note='Point estimates, plot arrays and data bindings recomputed independently; bootstrap procedure is source-reviewed, not rerun by this audit.')

    check('reported_values', verify_summary)

    def verify_exports():
        if export is None:
            return dict(passed=True, supplied=False)
        destination = Path(export)
        require(destination.is_dir(), 'Export directory missing')
        copied, all_export_hashes = [], {}
        sources = list((out / 'figures').glob('*'))
        sources += [out / name for name in ('comparison_summary.json', 'comparison_table.csv')]
        for source in sources:
            if not source.is_file():
                continue
            target = destination / source.name
            require(target.exists() and hashed(target) == hashed(source), f'Export mismatch/missing: {source.name}')
            copied.append(source.name)
        for path in destination.iterdir():
            if path.is_file() and path.name not in ('audit.json', 'audit_curve_values.json', 'SHA256SUMS.json'):
                all_export_hashes[path.name] = hashed(path)
        require(copied, 'No figures/data found to verify in export')
        return dict(passed=True, supplied=True, copied_files_verified=copied, exported_sha256=all_export_hashes)

    check('exports', verify_exports)
    passed_cells = sum(bool(item.get('passed')) for item in cell_checks)
    result = dict(passed=not failures and passed_cells == len(cells), protocol_sha256=protocol_hash,
                  started_unix=started, finished_unix=time.time(), checks=checks,
                  cells_expected=len(cells), cells_passed=passed_cells, cells=cell_checks,
                  method_diagnostics=counter_totals, failures=failures,
                  no_cases_omitted=passed_cells == len(cells),
                  snapshot_scope='Primary100 and longer200 estimates are independently scored and bound to frozen code/names. Snapshot trajectory equality is covered by the recorded unit tests, not by a saved raw trajectory.',
                  failure_policy='Nonfinite/missing/misaligned data fails the audit. Recorded line-search failures remain in all metrics and are disclosed here; a nonzero solver-failure count alone does not fail data integrity.',
                  audit_source_sha256=digest(__file__),
                  checked_file_sha256={str(Path(path).relative_to(ROOT)) if Path(path).is_relative_to(ROOT) else path: value
                                       for path, value in file_hashes.items()})
    write_json(out / 'audit.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--require-report', action='store_true')
    args = parser.parse_args()
    result = audit(args.out, export=args.export, require_report=args.require_report)
    print(json.dumps(dict(passed=result['passed'], cells_passed=result['cells_passed'],
                          failures=result['failures'], audit=str(args.out / 'audit.json'))))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
