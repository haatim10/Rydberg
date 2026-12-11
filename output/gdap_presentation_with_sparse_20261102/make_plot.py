"""Presentation-only replot of frozen audited curves; no estimator changes."""
from pathlib import Path
import csv
import hashlib
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/gdap-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
SOURCE = PROJECT / 'output/gdap_classical_focus_20261102/curve_values.csv'
SOURCE_MANIFEST = SOURCE.parent / 'focused_comparison.json'
SPARSE_SOURCE = PROJECT / 'output/gdap_comparison_20261102/extended_plot_values.json'
SNRS = [-10., -5., 0., 5., 10., 15.]
REFERENCES = [5., 12., 20.]
VARIANTS = {
    'matched': {'source': 'one_sweep_companion_nmse_minus10_to20', 'hs': 'hs1', 'sweeps': 1},
}
STYLES = {
    'compact_sparse': dict(color='#009E73', linestyle='--', marker='P'),
    'em100': dict(color='#60666F', linestyle=':', marker='s'),
    'hs1': dict(color='#7B3294', linestyle='-', marker='o'),
    'hs4': dict(color='#7B3294', linestyle='-', marker='o'),
    'gdap': dict(color='#D55E00', linestyle='--', marker='^'),
    'fast_gdap': dict(color='#0072B2', linestyle='-.', marker='D'),
}
LABELS = {'compact_sparse': 'Sparse + EM', 'em100': 'EM-GS', 'hs1': 'HS-GS (1 sweep)', 'hs4': 'HS-GS (4 sweeps)',
          'gdap': 'GDAP (ISIT, adapted)', 'fast_gdap': 'Fast GDAP (ISIT, adapted)'}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    with SOURCE.open(newline='') as handle:
        source_rows = list(csv.DictReader(handle))
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 14,
        'axes.titlesize': 17, 'axes.labelsize': 15,
        'xtick.labelsize': 13, 'ytick.labelsize': 13,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#6B7280', 'axes.labelcolor': '#202631',
        'text.color': '#202631', 'xtick.color': '#374151', 'ytick.color': '#374151',
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': True,
    })
    ledger = []
    figures = {}
    for name, config in VARIANTS.items():
        methods = ['em100', config['hs'], 'gdap', 'fast_gdap', 'compact_sparse']
        selected = [r for r in source_rows if r['figure'] == config['source']
                    and r['metric'] == 'nmse_db' and float(r['snr_db']) in SNRS]
        assert len(selected) == 72
        sparse = json.loads(SPARSE_SOURCE.read_text())
        for curve in sparse['values']:
            if curve['method'] == 'compact_sparse' and curve['metric'] == 'nmse_db' and curve['range'] == 'full':
                for snr, value in zip(curve['snrs'], curve['values']):
                    if snr in SNRS:
                        selected.append(dict(reference_db=curve['rsr'], method='compact_sparse', snr_db=snr, value=value))
        assert len(selected) == 90
        fig, axes = plt.subplots(1, 3, figsize=(16, 9), sharex=True, sharey=True)
        fig.patch.set_facecolor('white')
        for ax, reference in zip(axes, REFERENCES):
            ax.set_facecolor('white')
            ax.axvspan(-10, 0, color='#F1F3F5', zorder=0)
            ax.axvline(0, color='#C4C9D0', linewidth=.9, zorder=1)
            for method in methods:
                rows = [r for r in selected if float(r['reference_db']) == reference and r['method'] == method]
                rows.sort(key=lambda r: float(r['snr_db']))
                x = [float(r['snr_db']) for r in rows]
                y = [float(r['value']) for r in rows]
                assert x == SNRS and np.isfinite(y).all()
                line, = ax.plot(x, y, label=LABELS[method], **STYLES[method],
                    linewidth=2.7, markersize=6.7, markerfacecolor='white',
                    markeredgewidth=1.8, clip_on=False, zorder=3)
                np.testing.assert_array_equal(line.get_xdata(), x)
                np.testing.assert_array_equal(line.get_ydata(), y)
                ledger.extend(dict(variant=name, metric='nmse_db', reference_db=reference,
                    method=method, snr_db=s, value=v) for s, v in zip(x, y))
            ax.set_title(f'Reference strength: {reference:g} dB', pad=15, fontweight='medium')
            ax.set_xlim(-10, 15)
            ax.set_xticks(SNRS)
            ax.set_ylim(-29, 11)
            ax.set_yticks(np.arange(-25, 11, 5))
            ax.set_xlabel('SNR (dB)', labelpad=11)
            ax.grid(axis='both', color='#D8DCE2', linewidth=.7, alpha=.8, zorder=0)
            ax.tick_params(length=4, pad=7)
        axes[0].set_ylabel('Mean condition-level NMSE (dB)', labelpad=12)
        fig.suptitle('Channel estimation from −10 to 15 dB', y=.962,
                     fontsize=27, fontweight='semibold')
        fig.text(.5, .904, 'Same channels, pilots, known reference and noisy observations',
                 ha='center', fontsize=15, color='#586170')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
            bbox_to_anchor=(.5, .865), ncol=3, frameon=False, fontsize=13.5,
            handlelength=2.7, columnspacing=1.7, handletextpad=.65)
        fig.subplots_adjust(left=.078, right=.979, bottom=.235, top=.735, wspace=.15)
        fig.text(.5, .139,
            '32 antennas  •  3 users  •  30 pilots  •  Mean over 2-path, 4-path and random 3–7-path channels',
            ha='center', fontsize=12.5)
        fig.text(.5, .100,
            'EM-GS, HS-GS, GDAP and Fast GDAP: 100 final updates. Rank-based methods use held-out Rician selection.',
            ha='center', fontsize=11.5, color='#586170')
        if config['sweeps'] == 1:
            note = 'Sparse + EM: frozen noise-dependent regularization and iteration budgets. Shading: negative SNR. Lower NMSE is better.'
        else:
            note = 'HS-GS: four Hankel sweeps per update; GDAP/Fast GDAP: one. Shading marks negative SNR. Lower is better.'
        fig.text(.5, .061, note, ha='center', fontsize=11.5, color='#586170')
        basename = 'comparison_with_sparse_minus10_to15'
        for extension in ['png', 'pdf', 'svg']:
            path = OUT / f'{basename}.{extension}'
            fig.savefig(path, dpi=240, facecolor='white')
            figures[path.name] = sha(path)
        plt.close(fig)
    csv_path = OUT / 'plotted_values.csv'
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    manifest = dict(source=str(SOURCE), source_sha256=sha(SOURCE),
        sparse_source=str(SPARSE_SOURCE), sparse_source_sha256=sha(SPARSE_SOURCE),
        source_manifest_sha256=sha(SOURCE_MANIFEST), snrs=SNRS, references=REFERENCES,
        variants=VARIANTS, plotted_points=len(ledger), outputs=figures,
        values_sha256=sha(csv_path), script_sha256=sha(Path(__file__)),
        statement='Reporting-only replot. No new experiments, interpolation, refitting or changed metrics.')
    (OUT / 'plot_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({'output':str(OUT), 'points':len(ledger), 'figures':list(figures)}, indent=2))

if __name__ == '__main__':
    main()
