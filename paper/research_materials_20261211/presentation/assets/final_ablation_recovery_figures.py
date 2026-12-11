"""Replot the retained CSV data beside this script, without the research repo.

The adjacent provenance file preserves original source hashes and experiment
definitions. CSV hashes are checked before plotting. No simulations are run.
"""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PROVENANCE = json.loads(
    (HERE / "final_ablation_recovery_provenance.json").read_text()
)

def read_retained_csv(name):
    path = HERE / name
    expected = PROVENANCE["portable_inputs"][name]["sha256"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Retained evidence changed: {name}")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
})

ablation_data = read_retained_csv("final_ablation_controller.csv")
rows = [(row["method"], row["label"]) for row in ablation_data]
ablation_values = {
    row["method"]: float(row["mean_setting_nmse_db"]) for row in ablation_data
}
fig, ax = plt.subplots(figsize=(9.4, 3.35), layout="constrained")
for i, (key, label) in enumerate(rows):
    value = ablation_values[key]
    color = "#123A63" if key == "adaptive" else ("#008879" if key == "rank_loop" else "#737373")
    ax.plot(value, i, marker="o" if key != "rank_loop" else "D",
            markersize=9, color=color, linestyle="None", zorder=3)
    ax.annotate(f"{value:.3f}", (value, i), xytext=(9, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=13, color=color)
ax.set_yticks(range(len(rows)), [label for _, label in rows])
ax.invert_yaxis()
ax.set_ylim(4.55, -0.55)
ax.set_xlim(-14.8, -8.8)
ax.set_xticks([-14, -13, -12, -11, -10, -9])
ax.set_xlabel("Mean-setting NMSE (dB; lower is better)")
ax.grid(axis="x", alpha=.22)
ax.tick_params(axis="y", length=0, pad=12)
ax.spines["left"].set_visible(False)
for ext in ("pdf", "svg", "png"):
    fig.savefig(HERE / f"final_ablation_controller.{ext}", dpi=220)
plt.close(fig)
recovery_data = read_retained_csv("final_recovery_weak_reference.csv")
snrs = np.array([float(row["snr_db"]) for row in recovery_data])
assert all(float(row["rsr_db"]) == 5 for row in recovery_data)
mask = snrs >= 25
methods = [
    ("prior_mean", "Previous hybrid", "#737373", "--", "s"),
    ("algebraic20", "Algebraic + EM20", "#008879", ":", "D"),
    ("receiver_mean", "Complete receiver", "#123A63", "-", "o"),
]
fig, ax = plt.subplots(figsize=(9.4, 3.55), layout="constrained")
for key, label, color, ls, marker in methods:
    values = np.array([float(row[key]) for row in recovery_data])
    ax.plot(snrs[mask], values[mask], label=label, color=color,
            linestyle=ls, marker=marker, markersize=5, linewidth=2.25)
ax.axvline(30, color="#999999", linestyle="--", linewidth=1.1)
ax.text(30.5, -31.2, "Recovery eligible", fontsize=12, color="#555555")
ax.set_xlim(24.5, 60.5); ax.set_ylim(-68, -28)
ax.set_xticks([25, 30, 35, 40, 45, 50, 60])
ax.set_xlabel("SNR (dB)")
ax.set_ylabel("NMSE (dB)")
ax.grid(alpha=.22)
ax.legend(loc="lower left", frameon=False, fontsize=12.5)
for ext in ("pdf", "svg", "png"):
    fig.savefig(HERE / f"final_recovery_weak_reference.{ext}", dpi=220)
plt.close(fig)
print("Replotted two charts from verified retained CSVs; evidence unchanged.")
