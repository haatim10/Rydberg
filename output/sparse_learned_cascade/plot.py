"""Summarize and plot the matched Sparse + EM / learned cascade experiment."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent
BLUE = "#165B80"
ORANGE = "#A54A23"
PURPLE = "#704591"
GRID = "#DEE7EC"


def scores(groups, power, counts=None):
    if counts is None:
        denominator = power.sum(-1)[:, None, None, :]
        return np.stack([(10 * np.log10(group.sum(-1) / denominator)).mean((-1, -2))
                         for group in groups], axis=-1)
    denominator = np.einsum("rpd,bpd->brp", power, counts, optimize=True)[:, :, None, None, :]
    return np.stack([
        (10 * np.log10(np.einsum("rsfpd,bpd->brsfp", group, counts, optimize=True) / denominator))
        .mean((-1, -2)) for group in groups
    ], axis=-1)


def summarize(data):
    learned, sparse, cascade = data["learned"], data["sparse"], data["cascade"]
    hybrid, power = data["hybrid"], data["channel_power"]
    groups = (learned, sparse[:, :, 1:2], hybrid, cascade[:, :, :, -1], sparse[:, :, :1])
    nmse = scores(groups, power)
    draws = power.shape[-1]
    rng = np.random.default_rng(20261212062)
    counts = rng.multinomial(draws, np.full(draws, 1 / draws), size=(4000, power.shape[1]))
    boots = scores(groups, power, counts)
    diagnostic = nmse[..., 3, None] - nmse[..., :2]
    boot_delta = boots[..., 3, None] - boots[..., :2]
    lower, upper = np.quantile(boot_delta, (0.025, 0.975), axis=0)
    warm = data["snr_db"] <= float(data["warm_max_snr"])
    np.testing.assert_array_equal(nmse[:, ~warm, 2], nmse[:, ~warm, 0])
    np.testing.assert_array_equal(nmse[:, warm, 2], nmse[:, warm, 3])
    assert nmse.shape == (3, 11, 5) and np.isfinite(nmse).all() and (lower <= upper).all()

    def aggregate(estimate, baseline, mask):
        deltas = nmse[:, mask, estimate] - nmse[:, mask, baseline]
        samples = boots[:, :, mask, estimate] - boots[:, :, mask, baseline]
        return {"mean_delta_db": float(deltas.mean()), "cells_lower_nmse": int((deltas < 0).sum()),
                "cells": int(deltas.size), "min_db": float(deltas.min()), "max_db": float(deltas.max()),
                "paired_mean_95_interval_db": np.quantile(samples.mean((1, 2)), (0.025, 0.975)).tolist()}

    stage_effect = scores(tuple(cascade[:, :, :, stage] for stage in range(cascade.shape[3])), power)
    stats = {
        "low_snr_cascade_vs_learned": aggregate(3, 0, warm),
        "low_snr_cascade_vs_full_sparse": aggregate(3, 1, warm),
        "low_snr_cascade_vs_short_sparse": aggregate(3, 4, warm),
        "low_snr_short_sparse_vs_full_sparse": aggregate(4, 1, warm),
        "higher_snr_always_warm_vs_learned": aggregate(3, 0, ~warm),
        "low_snr_mean_change_from_sparse_start_by_learned_stage_db":
            (stage_effect[:, warm] - nmse[:, warm, 4, None]).mean((0, 1)).tolist(),
        "method_order": ["learned", "full_sparse", "switched_cascade", "always_warm", "short_sparse"],
        "nmse_db": nmse.tolist(), "reference_db": data["reference_db"].tolist(), "snr_db": data["snr_db"].tolist(),
    }
    return nmse, diagnostic, lower, upper, stats


def plot(data, nmse, diagnostic, lower, upper):
    refs, snrs = data["reference_db"], data["snr_db"]
    cutoff = float(data["warm_max_snr"])
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#718096", "text.color": "#182637",
        "xtick.color": "#475569", "ytick.color": "#475569", "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.0), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": (1.12, 1)})
    fig.subplots_adjust(left=0.103, right=0.978, top=0.767, bottom=0.156, hspace=0.57, wspace=0.18)
    fig.text(0.103, 0.937, "Starting the learned receiver with Sparse + EM", fontsize=20, weight="bold")
    fig.text(0.103, 0.891, "3 users · 32 receiver elements · 30 pilots · 144 matched cases per point",
             color="#475569", fontsize=10.5)
    top_styles = (("Learned receiver", BLUE, "o", "-"), ("Sparse + EM", ORANGE, "s", "--"),
                  ("Cascade through 5 dB", PURPLE, "D", ":"))
    bottom_styles = (("vs. learned receiver", BLUE, "o", "-"), ("vs. Sparse + EM", ORANGE, "s", "--"))
    top_handles = []
    bottom_handles = []
    for i, (top, bottom) in enumerate(axes.T):
        top.set_title(f"Reference {refs[i]:g} dB", fontsize=12.5, weight="bold", pad=9)
        top.axvspan(-10.6, cutoff, color=PURPLE, alpha=0.048, linewidth=0)
        bottom.axhline(0, color="#596775", linewidth=1.0)
        for j, (label, color, marker, style) in enumerate(top_styles):
            (line,) = top.plot(snrs, nmse[i, :, j], label=label, color=color, marker=marker,
                               linestyle=style, linewidth=1.85, markersize=4.2, markerfacecolor="white",
                               markevery=(j, 3))
            if i == 0:
                top_handles.append(line)
        for j, (label, color, marker, style) in enumerate(bottom_styles):
            bottom.fill_between(snrs, lower[i, :, j], upper[i, :, j], color=color, alpha=0.13, linewidth=0)
            (line,) = bottom.plot(snrs, diagnostic[i, :, j], label=label, color=color, marker=marker,
                                  linestyle=style, linewidth=1.65, markersize=4, markerfacecolor="white")
            if i == 0:
                bottom_handles.append(line)
        for ax in (top, bottom):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_xticks(snrs[::2])
            ax.set_xlim(-10.6, 15.6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        bottom.set_xlabel("SNR (dB)")
    axes[0, 0].set_ylabel("NMSE (dB)")
    axes[1, 0].set_ylabel("NMSE difference (dB)")
    fig.legend(handles=top_handles, loc="center left", bbox_to_anchor=(0.095, 0.834), ncol=3,
               frameon=False)
    fig.text(0.103, 0.437, "Cascade applied at every SNR", fontsize=10.8, weight="bold")
    fig.legend(handles=bottom_handles, loc="center right", bbox_to_anchor=(0.976, 0.446), ncol=2,
               frameon=False, fontsize=10)
    fig.text(0.103, 0.056, "Bottom row: below zero favors the cascade. Shading shows pointwise 95% paired intervals.",
             color="#475569", fontsize=9)
    fig.text(0.103, 0.029, "The cascade runs eight sparse rounds, then ten learned stages with the original weights.",
             color="#475569", fontsize=9)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"sparse_learned_cascade_nmse.{extension}", dpi=182, facecolor="white")
    plt.close(fig)


def main():
    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as source:
        data = dict(source)
    nmse, diagnostic, lower, upper, stats = summarize(data)
    plot(data, nmse, diagnostic, lower, upper)
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in stats.items() if key not in {"nmse_db"}}, indent=2))


if __name__ == "__main__":
    main()
