"""Create accuracy and paired-NMSE plots from the saved validation scores."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
COLORS = ("#64748B", "#176484", "#B65B22")


def nmse(errors, energy):
    per_path = 10 * np.log10(errors / energy[..., None])
    return per_path.mean(axis=-2)


def paired_intervals(errors, energy):
    rng = np.random.default_rng(20261211072)
    draws = energy.shape[-1]
    counts = rng.multinomial(draws, np.full(draws, 1 / draws), size=(4000, energy.shape[-2]))
    errors_sum = np.einsum("rspva,bpa->brspv", errors, counts, optimize=True)
    energy_sum = np.einsum("rspa,bpa->brsp", energy, counts, optimize=True)
    deltas = np.diff(nmse(errors_sum, energy_sum), axis=-1)
    return np.quantile(deltas, [0.025, 0.975], axis=0)


def main():
    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as data:
        errors, energy = data["errors"], data["energy"]
        references, snrs, sweeps = data["references"], data["snrs"], data["sweeps"]
    means = nmse(errors.sum(axis=-1), energy.sum(axis=-1))
    differences = np.diff(means, axis=-1)
    lo, hi = paired_intervals(errors, energy)

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.edgecolor": "#738092",
        "axes.labelcolor": "#182637",
        "axes.titleweight": "semibold",
        "text.color": "#182637",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 7.4), sharex=True, sharey="row",
        gridspec_kw={"height_ratios": [1.25, 1]},
    )
    fig.subplots_adjust(left=0.09, right=0.976, top=0.795, bottom=0.20, wspace=0.18, hspace=0.22)
    fig.text(0.09, 0.947, "HS-GS validation across Hankel sweep counts",
             fontsize=20, weight="bold")
    sample_count = energy.shape[-2] * energy.shape[-1]
    fig.text(0.09, 0.904, f"3 users  ·  32 receiver elements  ·  30 pilots  ·  {sample_count} paired cases per point",
             fontsize=11, color="#475569")
    upper_lines, lower_lines = [], []

    for j, reference in enumerate(references):
        top, bottom = axes[:, j]
        top.set_title(f"Reference {reference} dB", pad=9)
        for k, (n, marker, style) in enumerate(zip(sweeps, ("o", "s", "D"), ("-", "--", ":"))):
            line, = top.plot(snrs, means[j, :, k], linestyle=style, color=COLORS[k],
                             marker=marker, markersize=(8, 6, 4.5)[k], markerfacecolor="white",
                             markeredgewidth=1.5, linewidth=2, label=f"{n} {'sweep' if n == 1 else 'sweeps'}")
            if j == 0:
                upper_lines.append(line)
        for k, (marker, label) in enumerate(zip(("s", "D"), ("4 − 1 sweeps", "8 − 4 sweeps"))):
            x = snrs + (-0.32, 0.32)[k]
            y = differences[j, :, k]
            color = COLORS[k + 1]
            bottom.vlines(x, lo[j, :, k], hi[j, :, k], color=color, linewidth=1.25, alpha=0.7, zorder=2)
            bottom.hlines(lo[j, :, k], x - 0.20, x + 0.20, color=color, linewidth=1, zorder=2)
            bottom.hlines(hi[j, :, k], x - 0.20, x + 0.20, color=color, linewidth=1, zorder=2)
            line, = bottom.plot(x, y, color=color, marker=marker, markersize=5,
                                markerfacecolor="white", linewidth=1.4, label=label, zorder=3)
            if j == 0:
                lower_lines.append(line)
        bottom.axhline(0, color="#64748B", linestyle="--", linewidth=1, zorder=1)
        bottom.set_xlabel("SNR (dB)")
        bottom.set_xticks(snrs)
        bottom.set_xlim(snrs[0] - 1.9, snrs[-1] + 1.9)
        for ax in (top, bottom):
            ax.grid(axis="y", color="#DCE4EC", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    axes[0, 0].set_ylabel("NMSE (dB)")
    axes[1, 0].set_ylabel("Change in NMSE (dB)")
    fig.legend(handles=upper_lines, loc="center", bbox_to_anchor=(0.52, 0.855),
               ncol=3, frameon=False)
    fig.legend(handles=lower_lines, loc="center", bbox_to_anchor=(0.52, 0.092),
               ncol=2, frameon=False)
    fig.text(0.09, 0.056,
             "25 EM updates per rank candidate and 100 in the final fit. Points balance 2, 4, and random 3–7 paths.",
             fontsize=9.4, color="#475569")
    fig.text(0.09, 0.033,
             "Below zero favors more sweeps. Bars show pointwise 95% paired bootstrap intervals.",
             fontsize=9.4, color="#475569")
    fig.savefig(OUT / "hs_gs_sweeps_nmse.png", dpi=185, facecolor="white")
    fig.savefig(OUT / "hs_gs_sweeps_nmse.svg", facecolor="white")


if __name__ == "__main__":
    main()
