"""Render the saved, bounded dictionary-offset experiment; run no estimators."""
from pathlib import Path
import hashlib
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


OUT = Path(__file__).resolve().parent
SOURCE = OUT / 'summary.json'
OFFSETS = (0.0, 0.25, 0.5)
SNRS = (0.0, 15.0)
DICTIONARY_SIZES = {0.0: 256, 15.0: 128}
METHODS = ('hs1', 'receiver_mean', 'compact_sparse')
STYLES = {
    'hs1': ('HS-GS (1 sweep; Rician selection)', '#7B3294', 'o', '--', 2.5),
    'receiver_mean': ('Complete learned receiver', '#123A63', '*', '-.', 2.8),
    'compact_sparse': ('Sparse + EM', '#009E73', 'P', '-', 3.2),
}


def main():
    source_bytes = SOURCE.read_bytes()
    data = json.loads(source_bytes)
    rows = data['rows']
    lookup = {}
    for row in rows:
        key = (float(row['snr_db']), float(row['offset_bins']), row['method'])
        assert key not in lookup, f'Duplicate result: {key}'
        lookup[key] = float(row['nmse_db'])
    expected = {(snr, offset, method) for snr in SNRS for offset in OFFSETS for method in METHODS}
    assert set(lookup) == expected, 'Expected the complete two-SNR, three-offset, three-method experiment.'
    assert all(math.isfinite(value) for value in lookup.values())
    for snr in SNRS:
        for method in ('hs1', 'receiver_mean'):
            assert all(lookup[(snr, offset, method)] == lookup[(snr, 0.0, method)] for offset in OFFSETS), 'The dictionary-independent reference must be unchanged.'

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 15,
        'axes.labelsize': 16, 'axes.titlesize': 21,
        'xtick.labelsize': 15, 'ytick.labelsize': 15,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=240, sharey=False)
    fig.subplots_adjust(left=.085, right=.965, top=.70, bottom=.24, wspace=.24)
    fig.suptitle('Sensitivity to dictionary-grid mismatch', x=.5, y=.96, fontsize=30, fontweight='bold', color='#17324D')
    fig.text(.5, .889, 'New controlled bank: 128 paired channels  •  32 antennas  •  3 users  •  30 pilots  •  4 paths  •  RSR = 12 dB', ha='center', fontsize=14, color='#465565')
    handles = []
    for ax, snr in zip(axes, SNRS):
        all_values = []
        for method in METHODS:
            label, color, marker, line_style, width = STYLES[method]
            ys = [lookup[(snr, offset, method)] for offset in OFFSETS]
            all_values.extend(ys)
            line, = ax.plot(OFFSETS, ys, label=label, color=color, marker=marker,
                            linestyle=line_style, linewidth=width, markersize=11 if method == 'receiver_mean' else 8,
                            markeredgewidth=1.6, markerfacecolor=color if method == 'receiver_mean' else 'white',
                            zorder=4 if method == 'compact_sparse' else 3)
            assert list(line.get_xdata()) == list(OFFSETS) and list(line.get_ydata()) == ys
            if snr == SNRS[0]:
                handles.append(line)
        span = max(all_values) - min(all_values)
        padding = max(.4, .18 * span)
        ax.set_ylim(min(all_values) - padding, max(all_values) + padding)
        ax.set_xlim(-.025, .525)
        ax.set_xticks(OFFSETS, labels=('0', '0.25', '0.50'))
        ax.set_xlabel('Dictionary offset (active-grid bins)', labelpad=12)
        ax.set_ylabel('NMSE (dB)', labelpad=10)
        ax.set_title(f'SNR = {snr:g} dB  •  Dictionary size D = {DICTIONARY_SIZES[snr]}', pad=17, fontweight='bold', color='#17324D')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.grid(True, color='#DCE2E8', alpha=.85, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines['left'].set_color('#7B8793')
        ax.spines['bottom'].set_color('#7B8793')
    fig.legend(handles=handles, labels=[handle.get_label() for handle in handles],
               loc='upper center', bbox_to_anchor=(.5, .835), ncol=3, frameon=False,
               fontsize=14, columnspacing=2.1, handlelength=3)
    fig.text(.5, .143, 'Only Sparse + EM’s dictionary shifts; observations and budgets stay fixed. HS-GS and learned outputs are reused.',
             ha='center', fontsize=13, color='#344454')
    fig.text(.5, .096, 'Offsets use each panel’s own bin width; vertical scales differ. Learned = mean metrics of 3 fixed fits. Lower is better.',
             ha='center', fontsize=12.2, color='#53616F')
    fig.text(.5, .051, 'Flat reference curves are expected by design. This grid test makes no angle-spread, hardware or general robustness claim.',
             ha='center', fontsize=12.2, color='#53616F')
    generated = {}
    for suffix in ('png', 'pdf', 'svg'):
        target = OUT / f'grid_offset_nmse.{suffix}'
        fig.savefig(target, dpi=240, facecolor='white')
        generated[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    plt.close(fig)
    assert SOURCE.read_bytes() == source_bytes, 'Source changed while rendering.'
    (OUT / 'plot_provenance.json').write_text(json.dumps({
        'source': str(SOURCE), 'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
        'plot_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'verified_plotted_values': len(lookup), 'snrs_db': SNRS, 'offsets_bins': OFFSETS,
        'methods': METHODS, 'outputs_sha256': generated,
        'reporting_only': True,
    }, indent=2) + '\n')
    print(json.dumps({'figure': str(OUT / 'grid_offset_nmse.png'), 'verified_values': len(lookup), 'formats': list(generated)}, indent=2))


if __name__ == '__main__':
    main()
