"""Feature 5 (and the two new features) against SNR on the matched validation bank."""
import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tcom_start_ablation_20261020.starts import adaptive_path
from .protocol import BASE, REPORT, write_json, snr_bin_from_sigma2
from . import data as D
from .model import FixedHankelEstimator, FixConfig
from .train import feature_constants


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    val, _ = D.load_set("matched", "val")
    a, _ = D.paired_split(val, BASE["validation_mask_seed"])
    args = (a.z.double(), a.s.to(torch.complex128), a.b.to(torch.complex128), a.sigma2.double())
    ck = torch.load(adaptive_path(9101), map_location="cpu", weights_only=False)
    consts = feature_constants("matched")
    model = FixedHankelEstimator(FixConfig(extra_noise_features=True, **consts)).double()
    sd = {k: v.double() for k, v in ck["model"].items()}
    sd["net.0.weight"] = torch.cat([sd["net.0.weight"], torch.zeros(16, 2, dtype=torch.float64)], 1)
    model.load_state_dict(sd)          # extra columns zero: identical trajectory to L0
    feats = []
    for start in range(0, len(a), 256):
        sl = slice(start, start + 256)
        _, _, f = model(*(x[sl] for x in args), trace=True)
        feats.append(f)
    f = torch.cat(feats, 1).numpy()                      # (T, B, K, 10)
    bins = snr_bin_from_sigma2(a.sigma2).numpy()
    snrs = np.array(BASE["snrs"])
    summary = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    names = [(4, "Feature 5: log1p(noise proxy / power of current estimate)"),
             (8, "New: standardized log σ²"), (9, "New: standardized log reference-to-noise power")]
    colors = {0: "#257de0", 4: "#00b894", 9: "#f47230"}
    for ax, (j, title) in zip(axes, names):
        for t in (0, 4, 9):
            q = np.array([np.percentile(f[t, bins == k, :, j], [25, 50, 75]) for k in range(len(snrs))])
            ax.errorbar(snrs, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=colors[t],
                        marker="o", lw=2, ms=5, capsize=3, label=f"stage {t + 1}")
            summary[f"f{j + 1}_stage{t + 1}_median_by_snr"] = dict(zip(map(str, snrs), q[:, 1].round(4).tolist()))
            if j >= 8:
                break                                    # new features do not depend on the stage
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snrs)
        ax.grid(axis="y", color="#e5e5e5")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.text(0.01, -0.04, "Matched validation bank (2048 cases), L0 fit 9101 trajectory; median and IQR over cases and users.",
             fontsize=8.5, color="#666666")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(REPORT / f"features_vs_snr.{ext}", dpi=200, bbox_inches="tight")
    write_json(REPORT / "features_vs_snr.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
