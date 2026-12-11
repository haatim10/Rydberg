"""Reporting-only focused classical comparison from audited saved summaries."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/gdap-classical-focus-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / 'results/gdap_comparison_20261102'
NEGATIVE = ROOT / 'results/gdap_negative_snr_20261102'
DEFAULT = ROOT.parents[1] / 'output/gdap_classical_focus_20261102'
LABELS = {'em100': 'EM-GS (100)',
          'hs4': 'HS-GS (4 sweeps; Rician rank selection)',
          'hs1': 'HS-GS (1 sweep; Rician rank selection)',
          'gdap': 'GDAP (ISIT, adapted)', 'fast_gdap': 'Fast GDAP (ISIT, adapted)'}
COLORS = {'em100': '#646464', 'hs4': '#7B3294', 'hs1': '#7B3294',
          'gdap': '#D55E00', 'fast_gdap': '#0072B2'}
STYLES = {'em100': ':', 'hs4': '-', 'hs1': '-', 'gdap': '--', 'fast_gdap': '-.'}
VARIANTS = {'primary': ('em100', 'hs4', 'gdap', 'fast_gdap'),
            'one_sweep_companion': ('em100', 'hs1', 'gdap', 'fast_gdap')}
ZERO_FLOOR = 1e-6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def sources():
    main, negative = read(MAIN/'comparison_summary.json'), read(NEGATIVE/'negative_snr_summary.json')
    audit, negative_audit = read(MAIN/'audit.json'), read(NEGATIVE/'audit_negative.json')
    timing = read(MAIN/'timing_summary.json')
    assert audit['passed'] and audit['cells_passed'] == 153
    assert negative_audit['passed'] and negative_audit['cells_passed'] == 18
    assert main['status'] == negative['status'] == timing['status'] == 'complete'
    assert audit['checks']['reported_values']['summary_sha256'] == sha(MAIN/'comparison_summary.json')
    assert negative_audit['checks']['reported_values']['summary_sha256'] == sha(NEGATIVE/'negative_snr_summary.json')
    assert main['protocol_sha256'] == negative['parent_protocol_sha256'] == sha(MAIN/'protocol.json')
    assert negative['protocol_sha256'] == sha(NEGATIVE/'protocol.json')
    assert timing['protocol_sha256'] == main['protocol_sha256']
    for name, expected in timing['source_hashes'].items():
        assert sha(MAIN/name) == expected, name
    rows = main['cells'] + negative['cells']
    assert len(rows) == len({row['cell'] for row in rows}) == 171
    assert sum(row['count'] for row in rows) == 21888
    files = [MAIN/name for name in ('comparison_summary.json','protocol.json','audit.json',
             'timing_summary.json','timing_window1.json','timing_window2.json')]
    files += [NEGATIVE/name for name in ('negative_snr_summary.json','protocol.json','audit_negative.json')]
    return rows, timing, {str(path): sha(path) for path in files}


def save_figure(fig, target, outputs):
    for extension in ('png', 'pdf', 'svg'):
        path = target.with_suffix('.'+extension)
        fig.savefig(path, dpi=220)
        outputs[path.name] = sha(path)
    plt.close(fig)


def curve_figure(rows, variant, metric, maximum, target, outputs, ledger):
    methods = VARIANTS[variant]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.8), sharex=True, sharey=True)
    for ax, reference in zip(axes, (5., 12., 20.)):
        selected = [row for row in rows if row['rsr'] == reference and row['snr'] <= maximum]
        snrs = sorted({row['snr'] for row in selected})
        for method in methods:
            values = []
            for snr in snrs:
                cell_values = [row['methods'][method][metric] for row in selected if row['snr'] == snr]
                assert len(cell_values) == 3
                values.append(float(np.mean(cell_values)))
            plotted = np.where(np.asarray(values) > 0, values, np.nan) if metric == 'ber' else values
            line, = ax.plot(snrs, plotted, label=LABELS[method], color=COLORS[method],
                            ls=STYLES[method], lw=1.9, marker='o', ms=3.2, markerfacecolor='none')
            np.testing.assert_array_equal(line.get_xdata(), snrs)
            np.testing.assert_allclose(line.get_ydata(), plotted, rtol=0, atol=0, equal_nan=True)
            zero_snrs = [snr for snr, value in zip(snrs, values) if metric == 'ber' and value == 0]
            if zero_snrs:
                ax.scatter(zero_snrs, np.full(len(zero_snrs), ZERO_FLOOR), marker='v',
                           s=32, facecolors='none', edgecolors=COLORS[method], linewidths=1.1)
            ledger.append(dict(figure=target.name, variant=variant, metric=metric,
                               reference_db=reference, method=method, snrs=snrs,
                               values=values, zero_snrs=zero_snrs))
        ax.axvspan(-10, 0, color='#DCDCDC', alpha=.35, zorder=0)
        ax.axvline(0, color='#999999', lw=.7, ls=':', zorder=1)
        ax.set_title(f'Reference strength: {reference:g} dB')
        ax.set_xlabel('SNR (dB)')
        ax.set_xlim(-10, maximum)
        ax.set_xticks([-10,-5,0,5,10,15,20] if maximum == 20 else [-10,0,10,20,30,40,50,60])
        ax.grid(alpha=.2)
        if metric == 'ber':
            ax.set_yscale('log'); ax.set_ylim(ZERO_FLOOR*.55, 1.)
    axes[0].set_ylabel('Mean condition-level NMSE (dB)' if metric == 'nmse_db' else 'Bit error rate')
    title = 'Channel estimation' if metric == 'nmse_db' else 'Detection using the same data and detector'
    mode = '4-sweep HS-GS' if variant == 'primary' else '1-sweep HS-GS companion'
    fig.suptitle(f'{title}: {mode} | −10 to {maximum:g} dB', fontsize=15, fontweight='semibold', y=.99)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2,
               bbox_to_anchor=(.5,.925), frameon=False, columnspacing=2.2, handlelength=3.)
    note = 'Same channels, pilots, reference and noisy observations; 100 final updates. Structured methods: identical Rician rank selection.'
    note += '\nGray band: separately requested −10/−5 dB extension; original 0–60 dB primary study unchanged.'
    if metric == 'ber':
        note += '\nDownward triangles at 10⁻⁶ mark zero observed errors, not a BER estimate or bound.'
    fig.text(.5, .025, note, ha='center', fontsize=9, linespacing=1.4)
    fig.subplots_adjust(left=.065, right=.99, bottom=.23 if metric == 'ber' else .20, top=.73, wspace=.14)
    save_figure(fig, target, outputs)


def runtime_figure(timing, variant, target, outputs, runtime_rows):
    methods = VARIANTS[variant]
    fig, ax = plt.subplots(figsize=(10.6, 4.7))
    values = timing['comparison']['all']
    for index, method in enumerate(methods):
        value = values[method]
        first, second = value['window1']['p90_ms'], value['window2']['p90_ms']
        chosen = max(first, second)
        assert chosen == value['slower_p90_ms']
        line, = ax.plot([first, second], [index,index], color=COLORS[method], lw=2.3)
        point, = ax.plot([chosen], [index], 'o', color=COLORS[method], ms=8)
        assert float(point.get_xdata()[0]) == chosen
        ax.text(chosen*1.12, index, f'{chosen:.2f} ms', va='center', fontsize=11)
        for region in ('all', 'ordinary', 'weak_target'):
            record = timing['comparison'][region][method]
            runtime_rows.append(dict(variant=variant, region=region, method=method,
                window1_p90_ms=record['window1']['p90_ms'], window2_p90_ms=record['window2']['p90_ms'],
                slower_p90_ms=record['slower_p90_ms'], maximum_observed_ms=record['maximum_observed_ms']))
    ax.set_yticks(range(len(methods)), [LABELS[method] for method in methods]); ax.invert_yaxis()
    ax.set_xscale('log'); ax.set_xlim(min(values[m]['slower_p90_ms'] for m in methods)*.6,
                                   max(values[m]['slower_p90_ms'] for m in methods)*2.2)
    ax.set_xlabel('Channel-estimation p90 (ms; logarithmic scale)'); ax.grid(axis='x', alpha=.22)
    fig.suptitle('Channel-estimation time: original 0–60 dB grid', fontsize=15, fontweight='semibold', y=.98)
    fig.text(.5,.89,'153 settings; one CPU thread; slower p90 of two recorded current-host windows',ha='center',fontsize=10)
    fig.text(.5,.035,'Initialization, rank search and refit included where applicable; decoding and model loading excluded.\n'
             'Connecting segments show both window p90s, not confidence intervals. No negative-SNR timing was added.',
             ha='center',fontsize=9,linespacing=1.4)
    fig.subplots_adjust(left=.39,right=.97,bottom=.22,top=.80)
    save_figure(fig,target,outputs)


def verify_points(rows, ledger, timing, runtime_rows):
    checks = 0
    for curve in ledger:
        assert curve['method'] in VARIANTS[curve['variant']]
        for snr, observed in zip(curve['snrs'], curve['values']):
            matching = [row['methods'][curve['method']][curve['metric']] for row in rows
                        if row['rsr'] == curve['reference_db'] and row['snr'] == snr]
            assert len(matching) == 3 and math.isfinite(observed)
            assert math.isclose(observed, math.fsum(matching)/3, rel_tol=2e-12, abs_tol=2e-12)
            checks += 1
    for record in runtime_rows:
        original = timing['comparison'][record['region']][record['method']]
        assert record['slower_p90_ms'] == max(original['window1']['p90_ms'],original['window2']['p90_ms'])
        assert record['window1_p90_ms'] == original['window1']['p90_ms']
        assert record['window2_p90_ms'] == original['window2']['p90_ms']
        assert record['maximum_observed_ms'] == original['maximum_observed_ms']
    return dict(passed=True,curve_values_checked=checks,runtime_rows_checked=len(runtime_rows),
                inference='Read-only replot and source-value verification; no new experiments or statistical tests.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT);args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    rows,timing,source_hashes=sources()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    ledger=[];outputs={};runtime_rows=[]
    for variant in VARIANTS:
        for metric,maximum in (('nmse_db',20),('nmse_db',60),('ber',20),('ber',60)):
            metric_name='nmse' if metric=='nmse_db' else 'ber'
            target=out/f'{variant}_{metric_name}_minus10_to{maximum}'
            curve_figure(rows,variant,metric,maximum,target,outputs,ledger)
            print('FIGURE',str(target.with_suffix('.png')),flush=True)
        runtime_figure(timing,variant,out/f'{variant}_runtime_original_grid',outputs,runtime_rows)
    validation=verify_points(rows,ledger,timing,runtime_rows)
    metadata=dict(source_files_sha256=source_hashes,plotting_source_sha256=sha(__file__),
        no_new_experiments=True,independent_anchors=1152,condition_cases=21888,
        main_cells=153,negative_extension_cells=18,variants=VARIANTS,labels=LABELS,
        curves=ledger,runtime=runtime_rows,validation=validation,figure_sha256=outputs)
    (out/'focused_comparison.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    with (out/'curve_values.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['figure','variant','metric','reference_db','method','snr_db','value'])
        writer.writeheader()
        for curve in ledger:
            for snr,value in zip(curve['snrs'],curve['values']):
                writer.writerow({**{key:curve[key] for key in ('figure','variant','metric','reference_db','method')},'snr_db':snr,'value':value})
    with (out/'runtime_values.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(runtime_rows[0]));writer.writeheader();writer.writerows(runtime_rows)
    readme='''FOCUSED CLASSICAL COMPARISON: EM-GS, HS-GS AND THE ISIT FAMILY

Start with primary_nmse_minus10_to20.png, then primary_nmse_minus10_to60.png.
Every figure is available in PNG, PDF and SVG. These are new focused views of
already audited saved results, not new experiments.

WHY FOUR CURVES FOR THREE FAMILIES
EM-GS is exact Rician EM with 100 updates. HS-GS is the four-Hankel-sweep
version in the primary views. The ISIT family contains both GDAP and Fast GDAP,
adapted to the same noisy affine multiuser model. No learned controller,
complete learned receiver, sparse baseline or known-channel curve is included.

IMPORTANT HS-GS LABEL
The displayed HS-GS uses held-out Rician likelihood for rank selection, as do
the adapted ISIT methods. The original paper's HS-GS baseline used amplitude
validation for rank selection. These matched-control curves must not be
presented as an unchanged reproduction of that original published baseline.

ONE-SWEEP COMPANION
Files beginning one_sweep_companion replace four-sweep HS-GS with one-sweep
HS-GS. This matches the one Hankel sweep in each GDAP/Fast-GDAP update. Four
sweeps do more structural work per update; equal update counts alone do not
mean equal computational effort. Likelihood and optimizer differences remain.

MATCHED SETTINGS AND SCOPE
N=32, K=3, P=30. Same physical channels, pilots, reference and noisy observations.
All shown estimators use 100 final updates. Each structured method independently
selects rank 1-16 with 25 candidate updates, first 21 pilots for fitting and
last 9 for Rician validation, then restarts on all 30 pilots. EM-GS has no rank.
Reference strengths are 5/12/20 dB. Each curve averages the three path regimes
(2 paths, 4 paths, random 3-7 paths), with 128 paired channels per condition.
NMSE is the mean of condition-level dB scores; BER averages their bit-error rates.

The original 0-60 dB study has 153 settings. The separately requested -10/-5 dB
extension adds 18 settings on the SAME anchors: 171 settings and 21,888 coupled
SNR cases on 1,152 independent channels. The extension does not change original
primary tests or add independent channels. Shading identifies the added range.
Zero observed BER is marked with downward triangles at 1e-6; that display level
is not an estimated positive BER or a confidence bound.

RUNTIME
Runtime figures use the already completed current-host timing windows for the
original 0-60 dB grid only. Markers are the larger of the two window p90s; short
segments connect window values. Rank search, initialization and refit are
included where applicable; decoding, data generation and model loading are
excluded. A p90 is not a hard deadline. runtime_values.csv also retains the
original ordinary-SNR and weak-reference regional timing values.

PROVENANCE AND VERIFICATION
focused_comparison.json binds these views to the audited source summaries,
protocols, timing windows and audits by SHA-256. Every plotted point is checked
against its source JSON values. curve_values.csv and runtime_values.csv retain
exact numerical values. Existing exports, scientific code and audits are unchanged.
Reproduce from the isolated checkout: python -m gdap_comparison.classical_focus
ISIT reference: https://doi.org/10.1109/ISIT63088.2025.11195637
'''
    (out/'README.txt').write_text(readme)
    for path,expected in source_hashes.items():
        assert sha(path)==expected,'A source changed during plotting: '+path
    payload=list(out.glob('*.png'))+list(out.glob('*.pdf'))+list(out.glob('*.svg'))
    payload += [out/name for name in ('focused_comparison.json','curve_values.csv','runtime_values.csv','README.txt')]
    (out/'SHA256SUMS.json').write_text(json.dumps({path.name:sha(path) for path in sorted(payload)},indent=2)+'\n')
    payload.append(out/'SHA256SUMS.json')
    with zipfile.ZipFile(out/'Classical_Comparison_Only.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in payload:archive.write(path,path.name)
        archive.write(__file__,'code/classical_focus.py')
    print(json.dumps(dict(status='complete',out=str(out),**validation)),flush=True)


if __name__=='__main__':main()
