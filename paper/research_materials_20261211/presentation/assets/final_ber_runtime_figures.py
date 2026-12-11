"""Replot the audited BER and timing data bundled beside this script.

Requires NumPy and Matplotlib. Original workspace files are optional: when
present, their hashes and the selected values are checked again.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/rydberg-beamer-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = next((p for p in OUT.parents
             if (p / "output/learned_receiver_presentation_20261102/plotted_values.csv").is_file()), OUT)
BER = OUT / "final_ber_values.csv"
RUNTIME = OUT / "final_runtime_values.csv"
PROVENANCE = OUT / "final_ber_runtime_sources.json"
ORIGINAL_BER = ROOT / "output/learned_receiver_presentation_20261102/plotted_values.csv"
MANIFEST = ORIGINAL_BER.parent / "plot_manifest.json"
ORIGINAL_RUNTIME = ROOT / "output/gdap_comparison_20261102/accuracy_runtime_table.csv"
POINTS = ORIGINAL_RUNTIME.parent / "gdap_accuracy_runtime_values.json"
AUDIT = ROOT / "tmp/Rydberg_gdap/results/gdap_comparison_20261102/audit.json"
METHODS = ["receiver_mean", "compact_sparse", "hs1", "em100", "gdap", "fast_gdap"]
LABELS = {
    "receiver_mean": "Learned receiver", "compact_sparse": "Sparse EM",
    "hs1": "HS-GS", "em100": "EM-GS", "gdap": "GDAP", "fast_gdap": "Fast GDAP",
}
COLORS = {
    "receiver_mean": "#123A63", "compact_sparse": "#009E73",
    "hs1": "#7B3294", "em100": "#60666F", "gdap": "#D55E00",
    "fast_gdap": "#2999C9",
}
MARKERS = ["*", "P", "o", "s", "^", "D"]
LINES = ["-", "--", "-", ":", "--", "-."]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def export(fig, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)

def main():
    provenance = json.loads(PROVENANCE.read_text())
    source_record = provenance["sources_sha256"].copy()
    expected_data = provenance.get("bundled_data_sha256", {})
    if not expected_data and not ORIGINAL_BER.is_file():
        raise ValueError("Missing bundled-data hashes; restore the supplied provenance file.")
    for path in (BER, RUNTIME):
        if path.name in expected_data:
            assert sha(path) == expected_data[path.name], f"Bundled data changed: {path.name}"
    original_checks = []
    for relative, expected in source_record.items():
        path = ROOT / relative
        if path.is_file():
            assert sha(path) == expected
            original_checks.append(relative)
    rows = list(csv.DictReader(BER.open()))
    ber_rows = [r for r in rows if r["metric"] == "ber"]
    assert len(ber_rows) == 108
    lookup = {(float(r["reference_db"]), r["method"], float(r["snr_db"])): float(r["value"])
              for r in ber_rows}
    assert len(lookup) == 108
    if ORIGINAL_BER.is_file():
        originals = [r for r in csv.DictReader(ORIGINAL_BER.open()) if r["metric"] == "ber"]
        assert ber_rows == originals
    if MANIFEST.is_file():
        manifest = json.loads(MANIFEST.read_text())
        assert manifest["source_values_and_plot_artists_verified"]
        if ORIGINAL_BER.is_file():
            assert sha(ORIGINAL_BER) == manifest["values_sha256"]
        for name, expected in manifest["source_files_sha256"].items():
            path = Path(name)
            if path.is_file():
                assert sha(path) == expected
    if AUDIT.is_file():
        assert json.loads(AUDIT.read_text())["passed"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14,
        "axes.titlesize": 16, "axes.labelsize": 15,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#78818C", "axes.labelcolor": "#202631",
        "text.color": "#202631", "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    snrs = [-10, -5, 0, 5, 10, 15]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.15), sharex=True, sharey=True)
    for ax, ref in zip(axes, [5, 12, 20]):
        for method, marker, line in zip(METHODS, MARKERS, LINES):
            y = [lookup[(ref, method, s)] for s in snrs]
            assert min(y) > 0
            line_obj, = ax.plot(
                snrs, y, color=COLORS[method], linestyle=line, marker=marker,
                label=LABELS[method], lw=2.4 if method == "receiver_mean" else 1.7,
                markersize=8.5 if method == "receiver_mean" else 5.1,
                markerfacecolor=COLORS[method] if method == "receiver_mean" else "white",
                markeredgewidth=1.1, clip_on=False,
                zorder=8 if method == "receiver_mean" else 3,
            )
            np.testing.assert_array_equal(line_obj.get_xdata(), snrs)
            np.testing.assert_array_equal(line_obj.get_ydata(), y)
        ax.set_title(f"RSR = {ref} dB", pad=8)
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 0.7)
        ax.set_xlim(-10, 15)
        ax.set_xticks(snrs)
        ax.set_xlabel("SNR (dB)", labelpad=3)
        ax.grid(True, which="major", color="#D5DAE0", linewidth=.65)
        ax.tick_params(pad=3)
    axes[0].set_ylabel("Bit error rate", labelpad=5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.52, 1.015), ncol=3, frameon=False,
               fontsize=12.6, columnspacing=1.8, handlelength=2.5)
    fig.subplots_adjust(left=.072, right=.989, bottom=.145, top=.74, wspace=.15)
    export(fig, "final_ber_comparison")

    time_rows = [r for r in csv.DictReader(RUNTIME.open())
                 if r["region"] == "all" and r["method"] in METHODS]
    time_lookup = {r["method"]: r for r in time_rows}
    assert len(time_rows) == len(time_lookup) == 6
    if ORIGINAL_RUNTIME.is_file():
        originals = {r["method"]: r for r in csv.DictReader(ORIGINAL_RUNTIME.open())
                     if r["region"] == "all" and r["method"] in METHODS}
        assert time_lookup == originals
    points = ({(p["region"], p["method"]): p
               for p in json.loads(POINTS.read_text())["points"]}
              if POINTS.is_file() else {})
    for method, row in time_lookup.items():
        slower = float(row["slower_p90_ms"])
        assert slower == max(float(row["window1_p90_ms"]), float(row["window2_p90_ms"]))
        if points:
            assert math.isclose(slower, points[("all", method)]["slower_p90_ms"], rel_tol=1e-12)
    order = ["receiver_mean", "em100", "compact_sparse", "gdap", "fast_gdap", "hs1"]
    values = [float(time_lookup[m]["slower_p90_ms"]) for m in order]
    fig, ax = plt.subplots(figsize=(12.0, 4.15))
    y = np.arange(len(order))
    ax.barh(y, values, height=.65, color=[COLORS[m] for m in order])
    ax.set_yticks(y, [LABELS[m] for m in order], fontsize=15)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1, 220)
    ax.set_xticks([1, 5, 10, 50, 100, 200], labels=["1", "5", "10", "50", "100", "200"])
    ax.set_xlabel("Complete online p90 time (ms; logarithmic scale)", labelpad=5)
    ax.grid(axis="x", color="#D5DAE0", linewidth=.65)
    ax.set_axisbelow(True)
    for i, value in enumerate(values):
        ax.text(value * 1.06, i, f"{value:.2f}", va="center", fontsize=14)
    fig.subplots_adjust(left=.19, right=.975, bottom=.175, top=.97)
    export(fig, "final_runtime_comparison")
    provenance["bundled_data_sha256"] = {p.name: sha(p) for p in (BER, RUNTIME)}
    provenance["ber_points"] = len(ber_rows)
    provenance["timing_methods"] = order
    provenance["portable_replot"] = {
        "primary_inputs": [BER.name, RUNTIME.name],
        "original_workspace_required": False,
        "optional_original_sources_checked": original_checks,
        "ber_plot_arrays_checked": 108,
        "runtime_p90_max_checks": 6,
        "chart_layout_unchanged": True,
        "no_new_simulation": True,
    }
    assert provenance["sources_sha256"] == source_record
    PROVENANCE.write_text(json.dumps(provenance, indent=2) + "\n")
    print("Created BER and runtime charts from bundled data; original sources checked where available.")

if __name__ == "__main__":
    main()
