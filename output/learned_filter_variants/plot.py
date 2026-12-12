"""Plot the five paired NMSE curves at each reference strength."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
STYLES = {
    "filter_off": ("Filter off", "#626F7E", "x", "-."),
    "smooth_fixed": (r"Fixed $\tau$ and $\beta$", "#AD5D1A", "s", "--"),
    "adaptive_tau": (r"Adaptive $\tau$, fixed $\beta$", "#865399", "^", ":"),
    "adaptive_both": (r"Adaptive $\tau$ and $\beta$ (ours)", "#126080", "o", "-"),
    "optshrink": (r"OptShrink, fixed $\beta$", "#297E65", "D", (0, (5, 2, 1, 2))),
}


def main():
    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as data:
        errors = data["squared_error"]
        energy = data["channel_power"]
        references, snrs, variants = data["reference_db"], data["snr_db"], data["variants"]
    ratio = errors.sum(axis=-1) / energy.sum(axis=-1)[:, None, :, None, None]
    nmse = (10 * np.log10(ratio)).mean(axis=(2, 3))

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#718096",
        "axes.labelcolor": "#182637",
        "text.color": "#182637",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, len(references), figsize=(12.9, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.078, right=0.98, top=0.70, bottom=0.206, wspace=0.15)
    fig.text(0.078, 0.93, "Learned receiver filter variants", fontsize=21, weight="bold")
    cases = energy.shape[1] * energy.shape[2]
    fig.text(0.078, 0.873, f"3 users  ·  32 receiver elements  ·  30 pilots  ·  {cases} paired cases per point",
             fontsize=11, color="#475569")

    for i, (ax, ref) in enumerate(zip(axes, references)):
        ax.set_title(f"Reference {ref:g} dB", fontsize=13, weight="bold", pad=11)
        for j, variant in enumerate(variants):
            label, color, marker, linestyle = STYLES[variant]
            proposed = variant == "adaptive_both"
            # Stagger the markers so nearly identical adaptive curves are both visible.
            markevery = (0, 2) if proposed else (1, 2) if variant == "adaptive_tau" else None
            ax.plot(snrs, nmse[i, :, j], label=label, color=color, marker=marker,
                    linestyle=linestyle, linewidth=2.3 if proposed else 1.6,
                    markevery=markevery, markersize=5.3 if proposed else 5.0,
                    markerfacecolor=color if proposed else "white",
                    markeredgewidth=1.15, zorder=5 if variant == "adaptive_tau" else 4 if proposed else 3)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snrs[::2])
        ax.set_xlim(snrs[0] - 0.7, snrs[-1] + 0.7)
        ax.grid(axis="y", color="#DEE7F0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axes[0].set_ylabel("NMSE (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.52, 0.796), ncol=5,
               frameon=False, fontsize=10.1, columnspacing=1.35)
    fig.text(0.078, 0.061,
             "Each point averages three frozen fits and three path settings. All variants use the same ten EM steps per fit.",
             fontsize=9.7, color="#475569")
    fig.savefig(OUT / "learned_filter_variants_nmse.png", dpi=185, facecolor="white")
    fig.savefig(OUT / "learned_filter_variants_nmse.svg", facecolor="white")


if __name__ == "__main__":
    main()
