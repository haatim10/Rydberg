"""Read-only scientific replot of audited receiver and classical results."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/gdap-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
CHECKOUT = PROJECT / 'tmp/Rydberg_gdap'
SOURCE = PROJECT / 'output/gdap_comparison_20261102/extended_plot_values.json'
MAIN = CHECKOUT / 'results/gdap_comparison_20261102'
NEGATIVE = CHECKOUT / 'results/gdap_negative_snr_20261102'
SNRS = [-10., -5., 0., 5., 10., 15.]
REFERENCES = [5., 12., 20.]
METHODS = ['receiver_mean', 'compact_sparse', 'hs1', 'em100', 'gdap', 'fast_gdap']
LABELS = {'receiver_mean': 'Complete learned receiver', 'compact_sparse': 'Sparse + EM',
          'hs1': 'HS-GS (1 sweep; Rician selection)', 'em100': 'EM-GS',
          'gdap': 'GDAP (ISIT, adapted)', 'fast_gdap': 'Fast GDAP (ISIT, adapted)'}
STYLES = {
    'receiver_mean': dict(color='#123A63', linestyle='-', marker='*'),
    'compact_sparse': dict(color='#009E73', linestyle='--', marker='P'),
    'hs1': dict(color='#7B3294', linestyle='-', marker='o'),
    'em100': dict(color='#60666F', linestyle=':', marker='s'),
    'gdap': dict(color='#D55E00', linestyle='--', marker='^'),
    'fast_gdap': dict(color='#2999C9', linestyle='-.', marker='D'),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def source_data():
    source = read(SOURCE)
    original = read(MAIN/'comparison_summary.json')
    negative = read(NEGATIVE/'negative_snr_summary.json')
    main_audit = read(MAIN/'audit.json')
    negative_audit = read(NEGATIVE/'audit_negative.json')
    assert main_audit['passed'] and main_audit['cells_passed'] == 153
    assert negative_audit['passed'] and negative_audit['cells_passed'] == 18
    assert main_audit['checks']['reported_values']['summary_sha256'] == sha(MAIN/'comparison_summary.json')
    assert negative_audit['checks']['reported_values']['summary_sha256'] == sha(NEGATIVE/'negative_snr_summary.json')
    assert source['parent_summary_sha256'] == sha(MAIN/'comparison_summary.json')
    assert source['negative_summary_sha256'] == sha(NEGATIVE/'negative_snr_summary.json')
    assert source['parent_protocol_sha256'] == sha(MAIN/'protocol.json')
    assert source['negative_protocol_sha256'] == sha(NEGATIVE/'protocol.json')
    assert sha(SOURCE) == sha(NEGATIVE/'figures/extended_plot_values.json')
    assert read(SOURCE.parent/'SHA256SUMS.json')[SOURCE.name] == sha(SOURCE)
    rows = [row for row in original['cells']+negative['cells'] if row['snr'] in SNRS]
    assert len(rows) == 54 and sum(row['count'] for row in rows) == 6912
    for row in rows:
        for metric in ('nmse_db', 'ber'):
            assert row['methods']['receiver_mean'][metric] == row['methods']['adaptive_mean'][metric]
    lookup = {}
    for curve in source['values']:
        if curve['range'] == 'ordinary' and curve['method'] in METHODS and curve['metric'] in ('nmse_db', 'ber'):
            for snr, value in zip(curve['snrs'], curve['values']):
                if snr in SNRS:
                    key = (curve['metric'], curve['rsr'], curve['method'], snr)
                    assert key not in lookup
                    lookup[key] = value
    assert len(lookup) == 216
    checked = 0
    for (metric, reference, method, snr), value in lookup.items():
        pieces = [row['methods'][method][metric] for row in rows
                  if row['rsr'] == reference and row['snr'] == snr]
        assert len(pieces) == 3 and math.isfinite(value)
        assert math.isclose(value, math.fsum(pieces)/3, rel_tol=2e-12, abs_tol=2e-12)
        checked += 1
    files = [SOURCE, SOURCE.parent/'SHA256SUMS.json', MAIN/'comparison_summary.json',
             NEGATIVE/'negative_snr_summary.json', MAIN/'protocol.json', NEGATIVE/'protocol.json',
             MAIN/'audit.json', NEGATIVE/'audit_negative.json']
    return lookup, {str(path): sha(path) for path in files}, checked


def render(lookup, metric, ledger, outputs):
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), sharex=True, sharey=True)
    fig.patch.set_facecolor('white')
    for ax, reference in zip(axes, REFERENCES):
        ax.set_facecolor('white')
        ax.axvspan(-10, 0, color='#F1F3F5', zorder=0)
        ax.axvline(0, color='#C4C9D0', linewidth=.9, zorder=1)
        for method in METHODS:
            values = [lookup[(metric, reference, method, snr)] for snr in SNRS]
            prominent = method == 'receiver_mean'
            if metric == 'ber':
                assert min(values) > 0, 'This view must explicitly mark any zero observations'
            line, = ax.plot(SNRS, values, label=LABELS[method], **STYLES[method],
                            linewidth=3.6 if prominent else 2.35,
                            markersize=10.5 if prominent else 6.0,
                            markerfacecolor=STYLES[method]['color'] if prominent else 'white',
                            markeredgewidth=1.3 if prominent else 1.6,
                            clip_on=False, zorder=8 if prominent else 3)
            np.testing.assert_array_equal(line.get_xdata(), SNRS)
            np.testing.assert_array_equal(line.get_ydata(), values)
            ledger.extend(dict(metric=metric, reference_db=reference, method=method, snr_db=snr, value=value)
                          for snr, value in zip(SNRS, values))
        ax.set_title(f'Reference strength: {reference:g} dB', pad=15, fontweight='medium')
        ax.set_xlim(-10, 15); ax.set_xticks(SNRS)
        if metric == 'nmse_db':
            ax.set_ylim(-29, 11); ax.set_yticks(np.arange(-25, 11, 5))
        else:
            ax.set_yscale('log')
            minimum = min(value for key, value in lookup.items() if key[0] == 'ber')
            ax.set_ylim(10**math.floor(math.log10(minimum)), 1.)
        ax.set_xlabel('SNR (dB)', labelpad=11)
        ax.grid(axis='both', color='#D8DCE2', linewidth=.7, alpha=.8, zorder=0)
        ax.tick_params(length=4, pad=7)
    axes[0].set_ylabel('Mean condition-level NMSE (dB)' if metric == 'nmse_db' else 'Bit error rate', labelpad=12)
    title = 'Channel estimation' if metric == 'nmse_db' else 'Detection with the same data and detector'
    fig.suptitle(f'{title}: −10 to 15 dB', y=.966, fontsize=26, fontweight='semibold')
    fig.text(.5,.909,'Complete learned receiver and classical comparisons on identical observations',
             ha='center',fontsize=14.5,color='#586170')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5,.871), ncol=3, frameon=False, fontsize=12.6,
               handlelength=2.8,columnspacing=1.75,handletextpad=.65)
    fig.subplots_adjust(left=.078,right=.979,bottom=.25,top=.725,wspace=.15)
    fig.text(.5,.159,'32 antennas  •  3 users  •  30 pilots  •  128 paired channels/setting  •  Mean over 2, 4 and random 3–7 paths',
             ha='center',fontsize=11.7)
    fig.text(.5,.119,'EM-GS / HS-GS / GDAP / Fast GDAP: 100 final updates. Rank-based methods: Rician selection, 25 updates per rank.',
             ha='center',fontsize=11.1,color='#586170')
    fig.text(.5,.079,'Learned curve: mean metrics over 3 frozen fits, not an ensemble. Learned / Sparse + EM settings and budgets stay frozen.',
             ha='center',fontsize=11.1,color='#586170')
    fig.text(.5,.039,'Here the receiver returns its learned core; recovery benefits are not tested. Shading: negative SNR. Lower '+('NMSE' if metric=='nmse_db' else 'BER')+' is better.',
             ha='center',fontsize=11.1,color='#586170')
    basename = 'learned_receiver_'+('nmse' if metric=='nmse_db' else 'ber')+'_minus10_to15'
    for extension in ('png','pdf','svg'):
        path = OUT/f'{basename}.{extension}'
        fig.savefig(path,dpi=240,facecolor='white')
        outputs[path.name] = sha(path)
    plt.close(fig)


def main():
    lookup, sources, checked = source_data()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.titlesize':17,
        'axes.labelsize':15,'xtick.labelsize':13,'ytick.labelsize':13,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#6B7280',
        'axes.labelcolor':'#202631','text.color':'#202631','xtick.color':'#374151',
        'ytick.color':'#374151','pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
    ledger=[];outputs={}
    for metric in ('nmse_db','ber'):
        render(lookup,metric,ledger,outputs)
    assert len(ledger)==216
    with (OUT/'plotted_values.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(ledger[0]));writer.writeheader();writer.writerows(ledger)
    for path, expected in sources.items():
        assert sha(path)==expected, 'A source changed during rendering: '+path
    manifest=dict(source_files_sha256=sources,snrs=SNRS,references=REFERENCES,methods=METHODS,
        labels=LABELS,plotted_points=len(ledger),points_per_metric=108,
        independent_summary_mean_checks=checked,source_values_and_plot_artists_verified=True,
        receiver_equals_learned_core_on_all_54_displayed_conditions=True,
        independent_physical_anchors=1152,coupled_snr_cases=6912,
        outputs=outputs,values_sha256=sha(OUT/'plotted_values.csv'),script_sha256=sha(__file__),
        statement='Reporting-only replot of audited values; no new experiments, interpolation, refitting or statistical tests.')
    (OUT/'plot_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(OUT),points=len(ledger),figures=list(outputs),verified=True)),flush=True)


if __name__=='__main__':main()
