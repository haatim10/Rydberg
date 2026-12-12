"""Plot paired NMSE differences on two scales for the filter comparison."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

from plot import OUT, STYLES


def scores(error_sums, power_sums):
    return (10 * np.log10(error_sums / power_sums)).mean(axis=(-3, -2))


def main():
    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as data:
        errors, energy = data["squared_error"], data["channel_power"]
        references, snrs, variants = data["reference_db"], data["snr_db"], list(data["variants"])
    selected = ["smooth_fixed", "optshrink", "adaptive_tau", "adaptive_both"]
    errors = errors[..., [variants.index(key) for key in selected], :]
    nmse = scores(errors.sum(axis=-1), energy.sum(axis=-1)[:, None, :, None, None])
    differences = nmse[..., :3] - nmse[..., 3:]
    draws = energy.shape[-1]
    rng = np.random.default_rng(20261211083)
    counts = rng.multinomial(draws, np.full(draws, 1 / draws), size=(4000, energy.shape[1]))
    error_sums = np.einsum("rspfva,bpa->brspfv", errors, counts, optimize=True)
    power_sums = np.einsum("rpa,bpa->brp", energy, counts, optimize=True)
    boot = scores(error_sums, power_sums[:, :, None, :, None, None])
    paired = boot[..., :3] - boot[..., 3:]
    lower, upper = np.quantile(paired, [0.025, 0.975], axis=0)

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#718096",
        "axes.labelcolor": "#182637", "text.color": "#182637", "xtick.color": "#475569",
        "ytick.color": "#475569", "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(
        2, 3, figsize=(12.9, 7.1), sharex=True, sharey="row", gridspec_kw={"height_ratios": [1.3, 1]}
    )
    fig.subplots_adjust(left=0.091, right=0.98, top=0.773, bottom=0.168, hspace=0.56, wspace=0.16)
    fig.text(0.091, 0.934, "Zoom on the NMSE differences", fontsize=21, weight="bold")
    fig.text(0.091, 0.887,
             "Compared with the fully adaptive receiver  ·  Below zero favors the variant shown",
             fontsize=11, color="#475569")
    fig.text(0.091, 0.831, "Fixed smooth filter and OptShrink", fontsize=11, weight="bold")
    fig.text(0.091, 0.443, r"Adaptive $\tau$ with fixed $\beta$   ·   finer vertical scale",
             fontsize=11, weight="bold")
    top_handles = []
    for i, (top, bottom) in enumerate(axes.T):
        top.set_title(f"Reference {references[i]:g} dB", fontsize=12.5, weight="bold", pad=8)
        for j, ax in ((0, top), (1, top), (2, bottom)):
            label, color, marker, linestyle = STYLES[selected[j]]
            ax.fill_between(snrs, lower[i, :, j], upper[i, :, j], color=color, alpha=0.16, linewidth=0)
            line, = ax.plot(snrs, differences[i, :, j], color=color, marker=marker, linestyle=linestyle,
                            linewidth=1.8, markersize=4.5, markerfacecolor="white", label=label)
            if i == 0 and ax is top:
                top_handles.append(line)
        for ax in (top, bottom):
            ax.axhline(0, color="#126080", linewidth=1.25)
            ax.grid(axis="y", color="#DEE7F0", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_xticks(snrs[::2])
            ax.set_xlim(snrs[0] - 0.55, snrs[-1] + 0.55)
        bottom.set_xlabel("SNR (dB)")
        bottom.yaxis.set_major_locator(MaxNLocator(nbins=4))
        bottom.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    axes[0, 0].set_ylabel("NMSE difference (dB)")
    axes[1, 0].set_ylabel("NMSE difference (dB)")
    fig.legend(handles=top_handles, loc="center right", bbox_to_anchor=(0.98, 0.84),
               ncol=2, frameon=False, fontsize=10)
    fig.text(0.091, 0.056,
             "Shading shows pointwise 95% paired bootstrap intervals. The blue line is the fully adaptive receiver.",
             fontsize=9.6, color="#475569")
    fig.savefig(OUT / "learned_filter_variants_zoom.png", dpi=182, facecolor="white")
    fig.savefig(OUT / "learned_filter_variants_zoom.svg", facecolor="white")
    print("Mean NMSE differences and paired 95% intervals:",
          differences.mean((0, 1)), np.quantile(paired.mean((1, 2)), [0.025, 0.975], axis=0))


if __name__ == "__main__":
    main()
