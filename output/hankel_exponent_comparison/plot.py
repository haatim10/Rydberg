"""Plot matched NMSE and paired differences for the two filter exponents."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
BLUE = "#175A7C"
ORANGE = "#A64D1F"


def scores(error_sums, power_sums):
    return (10 * np.log10(error_sums / power_sums)).mean(axis=(-3, -2))


def main():
    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as data:
        errors, power = data["squared_error"], data["channel_power"]
        references, snrs, exponents = data["reference_db"], data["snr_db"], data["exponents"]
    nmse = scores(errors.sum(-1), power.sum(-1)[:, None, :, None, None])
    difference = nmse[..., 1] - nmse[..., 0]
    draws = power.shape[-1]
    rng = np.random.default_rng(20261211083)
    counts = rng.multinomial(draws, np.full(draws, 1 / draws), size=(4000, power.shape[1]))
    boot_error = np.einsum("rspfva,bpa->brspfv", errors, counts, optimize=True)
    boot_power = np.einsum("rpa,bpa->brp", power, counts, optimize=True)
    boot = scores(boot_error, boot_power[:, :, None, :, None, None])
    lower, upper = np.quantile(boot[..., 1] - boot[..., 0], [0.025, 0.975], axis=0)

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#718096", "text.color": "#182637",
        "xtick.color": "#475569", "ytick.color": "#475569", "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.6), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.22, 1]})
    fig.subplots_adjust(left=0.106, right=0.978, top=0.766, bottom=0.16, hspace=0.23, wspace=0.16)
    fig.text(0.106, 0.934, "Hankel shrinkage with p = 2 and p = 4", fontsize=20, weight="bold")
    fig.text(0.106, 0.882, "3 users · 32 array elements · 30 pilots · 144 matched cases per point",
             color="#475569")
    styles = ((BLUE, "o", "-"), (ORANGE, "s", "--"))
    labels = (r"Current filter ($p=2$)", r"Sharper filter ($p=4$)")
    handles = []
    assert tuple(exponents) == (2, 4)
    for ref_index, (top, bottom) in enumerate(axes.T):
        top.set_title(f"Reference {references[ref_index]:g} dB", fontsize=12, weight="bold", pad=8)
        for index, (color, marker, line_style) in enumerate(styles):
            line, = top.plot(snrs, nmse[ref_index, :, index], color=color, marker=marker,
                             linestyle=line_style, linewidth=1.85, markersize=4.5,
                             markerfacecolor="white", markevery=(index, 2), label=labels[index])
            if ref_index == 0:
                handles.append(line)
        bottom.fill_between(snrs, lower[ref_index], upper[ref_index], color=ORANGE, alpha=0.18,
                            linewidth=0)
        bottom.axhline(0, color=BLUE, linewidth=1.0)
        bottom.plot(snrs, difference[ref_index], color=ORANGE, linewidth=1.85, marker="s",
                    markerfacecolor="white", markersize=4.2)
        for ax in (top, bottom):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DEE7EE", linewidth=0.8)
            ax.set_xticks(snrs[::2])
            ax.set_xlim(-10.6, 15.6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        bottom.set_xlabel("SNR (dB)")
    axes[0, 0].set_ylabel("NMSE (dB)")
    axes[1, 0].set_ylabel(r"$p=4$ minus $p=2$ (dB)")
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.099, 0.829), ncol=2,
               frameon=False)
    fig.text(0.106, 0.057, "Below zero favors p = 4. Shading shows pointwise 95% paired bootstrap intervals.",
             color="#475569", fontsize=9.2)
    fig.text(0.106, 0.028, "Both filters use ten EM stages and the same three controllers trained with p = 2.",
             color="#475569", fontsize=9.2)
    assert nmse.shape == (3, 11, 2) and np.isfinite(nmse).all()
    assert np.isfinite(difference).all() and (lower <= upper).all()
    fig.savefig(OUT / "hankel_exponents_nmse.png", dpi=185, facecolor="white")
    fig.savefig(OUT / "hankel_exponents_nmse.svg", facecolor="white")
    print(f"Plotted {nmse.size} NMSE values and {difference.size} paired differences.")


if __name__ == "__main__":
    main()
