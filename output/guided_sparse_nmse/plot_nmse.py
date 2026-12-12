"""Plot NMSE for the zero-guidance control and the nonzero-guidance receiver."""

import json
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "sparse_learned_cascade"))
from plot import scores

BLUE = "#145A7C"
ORANGE = "#A54A23"
PURPLE = "#704591"


def main():
    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as data:
        groups = (data["learned"], data["sparse"], data["guided"])
        power, snrs, refs = data["channel_power"], data["snr_db"], data["reference_db"]
        eta, cutoff = float(data["eta"]), float(data["cutoff"])
    nmse = scores(groups, power)
    low = snrs <= cutoff
    difference = nmse[:, low, 2] - nmse[:, low, 1]
    draws = power.shape[-1]
    rng = np.random.default_rng(20261212062)
    counts = rng.multinomial(draws, np.full(draws, 1 / draws), size=(4000, power.shape[1]))
    sampled = scores(tuple(group[:, low] for group in groups[1:]), power, counts)
    boot_difference = sampled[..., 1] - sampled[..., 0]
    lo, hi = np.quantile(boot_difference, (0.025, 0.975), axis=0)
    np.testing.assert_array_equal(nmse[:, ~low, 2], nmse[:, ~low, 0])
    assert nmse.shape == (3, 11, 3) and np.isfinite(nmse).all() and (lo <= hi).all()

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#718096", "text.color": "#182637",
        "xtick.color": "#475569", "ytick.color": "#475569", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 3, figsize=(11.65, 7.35), sharey="row",
                             gridspec_kw={"height_ratios": (1.12, 1)})
    fig.subplots_adjust(left=0.106, right=0.98, top=0.783, bottom=0.157, hspace=0.69, wspace=0.19)
    fig.text(0.106, 0.943, "Learned Hankel guidance inside Sparse + EM", fontsize=20, weight="bold")
    fig.text(0.106, 0.9, "3 users · 32 receiver elements · 30 pilots · 144 matched cases per point",
             color="#475569", fontsize=10.5)
    styles = (("Learned receiver", BLUE, "o", "-"),
              (r"Sparse + EM ($\eta=0$)", ORANGE, "s", "--"),
              (rf"Guided hybrid ($\eta={eta:g}$)", PURPLE, "D", ":"))
    handles = []
    for i, (top, bottom) in enumerate(axes.T):
        top.set_title(f"Reference {refs[i]:g} dB", fontsize=12, weight="bold", pad=8)
        top.axvspan(snrs[0] - 0.6, cutoff, color=PURPLE, alpha=0.048, linewidth=0)
        for j, (label, color, marker, style) in enumerate(styles):
            (line,) = top.plot(snrs, nmse[i, :, j], label=label, color=color, marker=marker,
                               linestyle=style, linewidth=1.9, markersize=4.7,
                               markerfacecolor="white", markevery=(j, 3))
            if i == 0:
                handles.append(line)
        bottom.fill_between(snrs[low], lo[i], hi[i], color=PURPLE, alpha=0.2, linewidth=0)
        bottom.axhline(0, color="#6C7885", linewidth=1)
        bottom.plot(snrs[low], difference[i], color=PURPLE, marker="D", markerfacecolor="white",
                    linewidth=1.8, markersize=4.5)
        top.set_xticks(snrs[::2])
        top.set_xlim(snrs[0] - 0.6, snrs[-1] + 0.6)
        bottom.set_xticks(snrs[low][::2])
        bottom.set_xlim(snrs[0] - 0.6, cutoff + 0.6)
        for ax in (top, bottom):
            ax.set_xlabel("SNR (dB)")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DEE7EC", linewidth=0.8)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0, 0].set_ylabel("NMSE (dB)")
    axes[1, 0].set_ylabel("NMSE difference (dB)")
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.099, 0.849), ncol=3,
               frameon=False)
    fig.text(0.106, 0.454, r"Low-SNR detail: guided hybrid ($\eta=1.5$) minus Sparse + EM ($\eta=0$)",
             fontsize=11.2, weight="bold")
    fig.text(0.106, 0.078, "Below zero favors guidance. Bands show pointwise 95% intervals from paired resampling.",
             fontsize=9.1, color="#475569")
    fig.text(0.106, 0.051, "Guidance is applied in the last ten sparse rounds through 5 dB. Above 5 dB, the hybrid uses the learned receiver.",
             fontsize=9.1, color="#475569")
    fig.text(0.106, 0.024, r"The sparse budget and penalty are matched. The nonzero weight is $\eta=0.05P$ with $P=30$.",
             fontsize=9.1, color="#475569")
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"guided_sparse_nmse.{extension}", dpi=182, facecolor="white")
    plt.close(fig)
    (OUT / "summary.json").write_text(json.dumps({
        "reference_db": refs.tolist(), "snr_db": snrs.tolist(),
        "arm_order": ["learned_receiver", "sparse_em_eta_zero", "guided_hybrid"],
        "nmse_db": nmse.tolist(), "guidance_applied_up_to_snr_db": cutoff,
        "guidance_weight": eta, "low_snr_mean_gain_db": float(-difference.mean()),
        "mean_gain_paired_bootstrap_95_db": np.quantile(-boot_difference.mean((1, 2)), (0.025, 0.975)).tolist(),
        "cells_favoring_guidance": int(np.count_nonzero(difference < 0)),
        "low_snr_cells": int(difference.size), "largest_low_snr_gain_db": float(-difference.min()),
    }, indent=2, allow_nan=False) + "\n")
    print(f"Checked {nmse.size} plotted NMSE scores and {difference.size} paired low-SNR differences.")


if __name__ == "__main__":
    main()
