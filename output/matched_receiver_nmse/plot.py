"""Plot matched receiver NMSE and paired differences without timing data."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
COLORS = ("#126080", "#72528B", "#AA541A")
MARKERS = ("o", "s", "D")
STYLES = ("-", "--", (0, (4, 2, 1, 2)))


def scores(error_sums, power_sums, fit_count):
    per_fit = (10 * np.log10(error_sums / power_sums)).mean(axis=-1)
    return np.concatenate((per_fit[..., :fit_count].mean(axis=-1, keepdims=True),
                           per_fit[..., fit_count:]), axis=-1)


def main():
    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as data:
        errors, power = data["squared_error"], data["channel_power"]
        refs, snrs, methods = data["reference_db"], data["snr_db"], data["methods"]
        fit_count = len(data["fits"])
    nmse = scores(errors.sum(axis=-1), power.sum(axis=-1)[:, None, None, :], fit_count)
    difference = nmse[..., 1:] - nmse[..., :1]
    rng = np.random.default_rng(20261211084)
    draws = power.shape[-1]
    counts = rng.multinomial(draws, np.full(draws, 1 / draws), size=(4000, power.shape[1]))
    boot_errors = np.einsum("rsmpa,bpa->brsmp", errors, counts, optimize=True)
    boot_power = np.einsum("rpa,bpa->brp", power, counts, optimize=True)
    boot_nmse = scores(boot_errors, boot_power[:, :, None, None, :], fit_count)
    lower, upper = np.quantile(boot_nmse[..., 1:] - boot_nmse[..., :1], [0.025, 0.975], axis=0)

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#718096", "axes.labelcolor": "#182637",
        "text.color": "#182637", "xtick.color": "#475569", "ytick.color": "#475569", "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(
        2, 3, figsize=(12.5, 7.2), sharex=True, sharey="row", gridspec_kw={"height_ratios": [1.35, 1]},
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.782, bottom=0.176, wspace=0.16, hspace=0.32)
    fig.text(0.09, 0.933, "Channel-estimation accuracy on matched observations",
             fontsize=20, weight="bold")
    cases = power.shape[1] * draws
    fig.text(0.09, 0.889, f"3 users  ·  32 receiver elements  ·  30 pilots  ·  {cases} paired cases per point",
             color="#475569", fontsize=11)
    handles = []
    for i, (top, bottom) in enumerate(axes.T):
        top.set_title(f"Reference {refs[i]:g} dB", fontsize=13, weight="bold", pad=9)
        for j, name in enumerate(methods):
            line, = top.plot(snrs, nmse[i, :, j], label=name, marker=MARKERS[j], color=COLORS[j],
                             linestyle=STYLES[j], linewidth=2.1 if j == 0 else 1.7,
                             markerfacecolor=COLORS[j] if j == 0 else "white",
                             markeredgewidth=1.1, markersize=4.6, markevery=(j % 2, 2))
            if i == 0:
                handles.append(line)
            if j:
                bottom.fill_between(snrs, lower[i, :, j - 1], upper[i, :, j - 1],
                                    color=COLORS[j], alpha=0.15, linewidth=0)
                bottom.plot(snrs, difference[i, :, j - 1], marker=MARKERS[j], color=COLORS[j],
                            linestyle=STYLES[j], linewidth=1.7, markerfacecolor="white",
                            markeredgewidth=1.1, markersize=4.4, markevery=(j % 2, 2))
        bottom.axhline(0, color=COLORS[0], linewidth=1)
        bottom.set_xlabel("SNR (dB)")
        for ax in (top, bottom):
            ax.grid(axis="y", color="#DEE7F0", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_xticks(snrs[::2])
            ax.set_xlim(snrs[0] - 0.7, snrs[-1] + 0.7)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axes[0, 0].set_ylabel("NMSE (dB)")
    axes[1, 0].set_ylabel("Difference vs. learned (dB)")
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.535, 0.836), ncol=3, frameon=False)
    fig.text(0.09, 0.068,
             "Below zero favors the baseline in the lower panels. Shading shows pointwise 95% paired bootstrap intervals.",
             color="#475569", fontsize=9.4)
    fig.text(0.09, 0.043,
             "Points balance 2, 4, and random 3–7 paths. The learned curve averages three frozen fits.",
             color="#475569", fontsize=9.4)
    fig.savefig(OUT / "matched_receiver_nmse.png", dpi=185, facecolor="white")
    fig.savefig(OUT / "matched_receiver_nmse.svg", facecolor="white")


if __name__ == "__main__":
    main()
