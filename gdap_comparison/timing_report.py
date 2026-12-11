"""Audit complete timing windows and compare current-host accuracy and cost.

This reporting-only module never starts an estimator or edits frozen scientific
inputs. Neural model families pool the three separate fitted-model calls; they
do not time an ensemble, average calls before taking percentiles, or use old
published timing values.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/gdap-comparison-mpl')
import numpy as np

from .protocol import DEFAULT_OUT, REPLAY_METHODS, CONTROL_METHODS, GROUPS, write_json

METHODS = ('gdap', 'fast_gdap', 'hs1', 'hs4', 'em100',
           'adaptive_mean', 'receiver_mean', 'compact_sparse')
REGIONS = ('all', 'ordinary', 'weak_target')
RAW_METHODS = REPLAY_METHODS + CONTROL_METHODS
LABELS = {'gdap': 'Affine GDAP', 'fast_gdap': 'Affine Fast GDAP',
          'hs1': 'Rician HS-GS (1 sweep)', 'hs4': 'Rician HS-GS (4 sweeps)',
          'em100': 'Rician EM (100)', 'adaptive_mean': 'Learned controller alone',
          'receiver_mean': 'Complete receiver', 'compact_sparse': 'Sparse + EM'}
COLORS = {'gdap': '#D55E00', 'fast_gdap': '#E69F00', 'hs1': '#882255',
          'hs4': '#CC79A7', 'em100': '#777777', 'adaptive_mean': '#009E73',
          'receiver_mean': '#0072B2', 'compact_sparse': '#222222'}
MARKERS = {'gdap': 'o', 'fast_gdap': 's', 'hs1': '^', 'hs4': 'v',
           'em100': 'D', 'adaptive_mean': 'P', 'receiver_mean': '*', 'compact_sparse': 'X'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def in_region(record, region):
    return {'all': True, 'ordinary': record['snr'] <= 20,
            'weak_target': record['rsr'] == 5 and record['snr'] > 30}[region]


def summarize_window(window, protocol, digest):
    """Return audited per-region latency summaries without accessing files."""
    if window['protocol_sha256'] != digest:
        raise ValueError('Timing window and comparison protocol hashes differ')
    number = int(window['window'])
    if number not in (1, 2):
        raise ValueError('Expected timing window1 or window2')
    if not window['complete_calls'] or window['batch_size'] != 1 or window['cpu_threads'] != 1:
        raise ValueError('Timing must measure complete batch-one single-thread calls')
    if window['timing_count_per_cell'] != 3:
        raise ValueError('Expected three timing anchors per condition')
    if set(window['methods']) != set(RAW_METHODS) or len(window['methods']) != len(RAW_METHODS):
        raise ValueError('Timing window has missing or duplicate raw methods')
    regimes = [pair[0] for pair in protocol['regimes']]
    cells = {(regime, float(ref), float(snr)) for regime in regimes
             for ref in protocol['rsrs'] for snr in protocol['snrs']}
    if len(cells) != 153:
        raise ValueError('Expected the complete153-condition timing grid')
    first = 500 if number == 1 else 600
    expected = {(regime, ref, snr, index, method)
                for regime, ref, snr in cells for index in range(first, first+3) for method in RAW_METHODS}
    records = window['records']
    keys = [(r['regime'], float(r['rsr']), float(r['snr']), int(r['index']), r['method']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate timing calls')
    if set(keys) != expected or len(records) != 5508:
        raise ValueError(f'Incomplete timing window: {len(records)} calls; expected5508')
    if not all(np.isfinite(r['ms']) and r['ms'] > 0 for r in records):
        raise ValueError('Timing records must be finite positive milliseconds')
    regions = {}
    for region in REGIONS:
        subset = [r for r in records if in_region(r, region)]
        selected_cells = {(r['regime'], r['rsr'], r['snr']) for r in subset}
        methods = {}
        for name in METHODS:
            members = GROUPS.get(name, [name])
            values = np.array([r['ms'] for r in subset if r['method'] in members], dtype=np.float64)
            expected_count = len(selected_cells)*3*len(members)
            if len(values) != expected_count:
                raise ValueError(f'Unbalanced model calls in {region}/{name}')
            methods[name] = dict(count=len(values), individual_model_fits=len(members),
                                 median_ms=float(np.median(values)), p90_ms=float(np.quantile(values, .9)),
                                 maximum_ms=float(values.max()), mean_ms=float(values.mean()))
        regions[region] = dict(cells=len(selected_cells), methods=methods)
    if [regions[r]['cells'] for r in REGIONS] != [153, 45, 24]:
        raise ValueError('Unexpected region sizes')
    return dict(window=number, total_calls=len(records), timing_worlds=len(records)//len(RAW_METHODS),
                regions=regions, aggregation='Pool separate single-fit calls within a neural family; no ensemble.')


def combine(windows, comparison):
    """Link accuracy with the slower p90 across two independently timed windows."""
    if comparison['status'] != 'complete' or len(comparison['cells']) != 153:
        raise ValueError('Timing figures require the complete153-cell accuracy summary')
    if set(windows) != {'1', '2'}:
        raise ValueError('Both timing windows are required')
    output = {}
    for region in REGIONS:
        accuracy = comparison['regions'][region]['methods']
        methods = {}
        for method in METHODS:
            first = windows['1']['regions'][region]['methods'][method]
            second = windows['2']['regions'][region]['methods'][method]
            slower = '1' if first['p90_ms'] >= second['p90_ms'] else '2'
            methods[method] = dict(
                window1=first, window2=second, slower_p90_window=int(slower),
                slower_p90_ms=max(first['p90_ms'], second['p90_ms']),
                maximum_observed_ms=max(first['maximum_ms'], second['maximum_ms']),
                mean_setting_nmse_db=float(accuracy[method]['mean_setting_nmse_db']),
                nmse_ci95_db=accuracy[method].get('ci95_db'),
                ber=accuracy[method].get('ber'),
                pooled_linear_nmse=accuracy[method].get('pooled_linear_nmse'))
        output[region] = methods
    return output


def make_plots(comparison, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    target.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    titles = {'all': 'All 153 settings', 'ordinary': 'Ordinary SNR: 0–20 dB',
              'weak_target': 'RSR 5 dB, SNR >30 dB'}
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7))
    ledger = []
    for ax, region in zip(axes, REGIONS):
        for method in METHODS:
            value = comparison[region][method]
            x, y = value['slower_p90_ms'], value['mean_setting_nmse_db']
            x1, x2 = value['window1']['p90_ms'], value['window2']['p90_ms']
            # Connecting the two window p90s shows timing variability, not a CI.
            ax.plot([min(x1, x2), max(x1, x2)], [y, y], color=COLORS[method], alpha=.45, linewidth=1.6)
            ax.scatter(x, y, color=COLORS[method], marker=MARKERS[method],
                       s=110 if method=='receiver_mean' else 54, label=LABELS[method], zorder=4)
            ledger.append(dict(region=region, method=method, slower_p90_ms=x, nmse_db=y,
                               window_p90_ms=[x1, x2]))
        ax.set_xscale('log')
        ax.set_xlabel('Channel estimation p90 (ms; log scale)')
        ax.set_title(titles[region])
        ax.grid(True, alpha=.2)
    axes[0].set_ylabel('Mean condition-level NMSE (dB; lower is better)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(.5, 1.01), columnspacing=1.7)
    fig.text(.5, .018, 'Markers use the slower p90 of two current-host windows; horizontal segments join both window p90s.\n'
                      'Initialization, rank search and refit included where applicable; decoding excluded. Classical final fits: 100 updates.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.065, right=.99, bottom=.23, top=.76, wspace=.27)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(target/f'gdap_accuracy_runtime.{extension}', dpi=240)
    plt.close(fig)
    write_json(target/'gdap_accuracy_runtime_values.json', dict(points=ledger,
        interpretation='Window range is descriptive variability, not a confidence interval. No historical published timing values are used.'))


def write_csv(path, comparison):
    fields = ['region', 'method', 'mean_setting_nmse_db', 'pooled_linear_nmse', 'ber',
              'window1_count', 'window1_median_ms', 'window1_p90_ms', 'window1_maximum_ms',
              'window2_count', 'window2_median_ms', 'window2_p90_ms', 'window2_maximum_ms',
              'slower_p90_ms', 'slower_p90_window', 'maximum_observed_ms']
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for region in REGIONS:
            for method in METHODS:
                value = comparison[region][method]
                row = dict(region=region, method=method,
                           **{k:value[k] for k in ('mean_setting_nmse_db','pooled_linear_nmse','ber',
                             'slower_p90_ms','slower_p90_window','maximum_observed_ms')})
                for window in (1,2):
                    row.update({f'window{window}_{key}':value[f'window{window}'][key]
                                for key in ('count','median_ms','p90_ms','maximum_ms')})
                writer.writerow(row)


def report(out):
    protocol = json.loads((out/'protocol.json').read_text())
    digest = sha(out/'protocol.json')
    accuracy_path = out/'comparison_summary.json'
    accuracy = json.loads(accuracy_path.read_text())
    if accuracy.get('protocol_sha256') != digest:
        raise ValueError('Accuracy summary and current protocol differ')
    sources = {'protocol.json': digest, 'comparison_summary.json': sha(accuracy_path)}
    windows = {}
    for number in (1,2):
        path = out/f'timing_window{number}.json'
        raw = json.loads(path.read_text())
        if raw['window'] != number:
            raise ValueError('Timing filename/window mismatch')
        windows[str(number)] = summarize_window(raw, protocol, digest)
        sources[path.name] = sha(path)
    comparison = combine(windows, accuracy)
    result = dict(status='complete', protocol_sha256=digest, source_hashes=sources,
                  windows=windows, comparison=comparison,
                  timing_budget=dict(selection_steps=protocol['selection_steps'],final_steps=protocol['final_steps'],
                                     longer_accuracy_snapshots_excluded_from_timing=True),
                  interpretation='Current-host complete batch-one inference. Neural family percentiles pool three separate fixed-model calls; models are not ensembled. Slower of two window p90s is used, not a historical number or a hard real-time guarantee.')
    write_json(out/'timing_summary.json',result)
    write_csv(out/'accuracy_runtime_table.csv',comparison)
    make_plots(comparison,out/'figures')
    return result


def self_test():
    """Synthetic in-memory record checks; no timing or estimator is executed."""
    snrs = (0.,5.,10.,15.,20.,22.5,25.,27.5,30.,32.5,35.,37.5,40.,42.5,45.,50.,60.)
    protocol = dict(regimes=[['L2',2],['L4',4],['random3to7',None]],rsrs=[5.,12.,20.],snrs=snrs)
    records = [dict(regime=regime,rsr=ref,snr=snr,index=index,method=method,ms=float(j+1))
               for regime,_ in protocol['regimes'] for ref in protocol['rsrs'] for snr in snrs
               for index in range(500,503) for j,method in enumerate(RAW_METHODS)]
    raw = dict(protocol_sha256='synthetic',window=1,complete_calls=True,batch_size=1,cpu_threads=1,
               timing_count_per_cell=3,methods=list(RAW_METHODS),records=records)
    summary = summarize_window(raw,protocol,'synthetic')
    assert summary['total_calls']==5508 and summary['timing_worlds']==459
    assert summary['regions']['all']['methods']['receiver_mean']['count']==1377
    assert summary['regions']['ordinary']['methods']['gdap']['count']==135
    assert summary['regions']['weak_target']['methods']['gdap']['count']==72
    assert summary['regions']['all']['methods']['receiver_mean']['median_ms']==2
    assert summary['regions']['all']['methods']['receiver_mean']['p90_ms']==3
    reversed_summary = summarize_window(dict(raw,records=list(reversed(records))),protocol,'synthetic')
    assert reversed_summary==summary
    for malformed in (records[:-1],records+[records[0]]):
        try:
            summarize_window(dict(raw,records=malformed),protocol,'synthetic')
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed record coverage was accepted')
    second = json.loads(json.dumps(summary))
    second['window'] = 2
    for region in REGIONS:
        for value in second['regions'][region]['methods'].values():
            value['p90_ms'] *= 2
    accuracy = dict(status='complete', cells=[{} for _ in range(153)],
                    regions={region:dict(methods={method:dict(mean_setting_nmse_db=-10.,ber=.01,
                        pooled_linear_nmse=.1) for method in METHODS}) for region in REGIONS})
    combined = combine({'1':summary,'2':second},accuracy)
    assert combined['all']['receiver_mean']['slower_p90_ms']==6.
    assert combined['all']['receiver_mean']['slower_p90_window']==2
    assert combined['all']['receiver_mean']['mean_setting_nmse_db']==-10.
    print('Timing-report synthetic checks passed: coverage, grouping, region counts, order invariance, rejection and slower-window selection.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    result=report(args.out)
    print(json.dumps(dict(status=result['status'],figures=str(args.out/'figures'),
                          calls_per_window={k:v['total_calls'] for k,v in result['windows'].items()})))


if __name__=='__main__':
    main()
