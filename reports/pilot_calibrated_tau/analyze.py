"""Phase 3: tables, paired bootstrap intervals and figures."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import HERE, PATHS, protocol, pooled_db

NB = 2000


def main():
    p = protocol()
    z = np.load(HERE / "test_errors.npz")
    sel = json.loads((HERE / "selected_c.json").read_text())["selected"]
    settings = list(z["settings"])
    cands = z["candidates"]
    n = p["test_draws_per_path"]
    path_of = np.repeat(np.arange(len(PATHS)), n)
    groups = [np.flatnonzero(path_of == g) for g in range(len(PATHS))]
    rng = np.random.default_rng(20261213)
    boots = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(NB)]
    out = {}
    for i, key in enumerate(settings):
        en = z["energy"][i]
        L, C, S = z["learned"][i], z["calibrated"][i], z["sparse"][i]
        G = z["genie_grid"][i]                                        # (fits, 144, J)
        # genie constant: per fit, the grid c with the best figure statistic on the test truth
        gidx = [int(np.argmin([pooled_db(G[f, :, j], en, path_of) for j in range(G.shape[-1])]))
                for f in range(G.shape[0])]
        Gc = np.stack([G[f, :, gidx[f]] for f in range(G.shape[0])])

        def stat(arr, idx):
            if arr.ndim == 1:
                return pooled_db(arr[idx], en[idx], path_of[idx])
            return float(np.mean([pooled_db(a[idx], en[idx], path_of[idx]) for a in arr]))

        arms = dict(learned=L, calibrated=C, sparse=S, genie_constant=Gc)
        full = np.arange(len(en))
        nm = {k: stat(v, full) for k, v in arms.items()}
        bs = {k: np.array([stat(v, b) for b in boots]) for k, v in arms.items()}

        def diff(a, b):
            d = bs[a] - bs[b]
            return [nm[a] - nm[b], float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

        gain = bs["learned"] - bs["calibrated"]
        room = bs["learned"] - bs["genie_constant"]
        rec = gain / room
        out[key] = dict(
            nmse_db=nm,
            selected_c=sel[key]["c"], genie_c=[None if np.isnan(cands[j]) else float(cands[j]) for j in gidx],
            calibrated_minus_learned=diff("calibrated", "learned"),
            calibrated_minus_sparse=diff("calibrated", "sparse"),
            learned_minus_sparse=diff("learned", "sparse"),
            calibrated_minus_genie=diff("calibrated", "genie_constant"),
            genie_minus_learned=diff("genie_constant", "learned"),
            recovered_fraction=[(nm["learned"] - nm["calibrated"]) / (nm["learned"] - nm["genie_constant"]),
                                float(np.percentile(rec, 2.5)), float(np.percentile(rec, 97.5))]
            if nm["learned"] - nm["genie_constant"] > 0.05 else None,
        )
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    table(out, p)
    figure(out, p)


def table(out, p):
    ci = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    lines = ["| Ref / SNR | c (pilot) | c (genie) | Learned | Calibrated | Sparse + EM | Genie constant† | "
             "Calibrated − learned | Calibrated − Sparse + EM | Learned − Sparse + EM |",
             "|---" * 10 + "|"]
    for key, r in out.items():
        nm = r["nmse_db"]
        gc = r["genie_c"][0]
        lines.append(f"| {key} | {r['selected_c']:.3g} | {gc:.3g} | {nm['learned']:.2f} | {nm['calibrated']:.2f} | "
                     f"{nm['sparse']:.2f} | {nm['genie_constant']:.2f} | {ci(r['calibrated_minus_learned'])} | "
                     f"{ci(r['calibrated_minus_sparse'])} | {ci(r['learned_minus_sparse'])} |")
    (HERE / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRIDC = "#191919", "#666666", "#e5e5e5"


def figure(out, p):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "svg.fonttype": "none"})
    refs, snrs = p["reference_db"], np.array(p["snr_db"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=(1.3, 1)))
    spec = [("learned", "Learned receiver", BLUE, "o", "-"),
            ("calibrated", "Pilot-calibrated c (same receiver)", AQUA, "^", "-"),
            ("sparse", "Sparse + EM", ORANGE, "D", "-"),
            ("genie_constant", "Genie constant c (true channel; reference only)", YELLOW, "v", (0, (1, 1.5)))]
    for j, ref in enumerate(refs):
        ax, dx = axes[0, j], axes[1, j]
        rows = [out[f"{ref}/{s:g}"] for s in snrs]
        for k, lab, col, mk, ls in spec:
            ax.plot(snrs, [r["nmse_db"][k] for r in rows], color=col, marker=mk, ls=ls, lw=2,
                    ms=7 if k != "genie_constant" else 5, mec="white", mew=0.8, label=lab)
        for k, lab, col, mk in (("calibrated_minus_learned", "Calibrated − learned", AQUA, "^"),
                                ("learned_minus_sparse", "Learned − Sparse + EM", BLUE, "o"),
                                ("calibrated_minus_sparse", "Calibrated − Sparse + EM", ORANGE, "D")):
            d = np.array([r[k] for r in rows])
            dx.fill_between(snrs, d[:, 1], d[:, 2], color=col, alpha=0.18, lw=0)
            dx.plot(snrs, d[:, 0], color=col, marker=mk, lw=2, ms=6, mec="white", mew=0.8, label=lab)
        dx.axhline(0, color=INK2, lw=1)
        ax.set_title(f"Reference {ref} dB", fontweight="bold")
        dx.set_xlabel("SNR (dB)")
        for a in (ax, dx):
            a.grid(axis="y", color=GRIDC, lw=0.8)
            a.set_xticks(snrs)
    axes[0, 0].set_ylabel("NMSE (dB)")
    axes[1, 0].set_ylabel("Paired difference (dB)\nbelow 0 = first method better")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    axes[1, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.text(0.01, -0.03, "Fresh test bank: 144 matched cases per point (48 each of 2, 4 and random 3–7 paths). "
             "Learned and calibrated curves average three frozen fits.\nShading: 95% bootstrap intervals over matched "
             "cases, stratified by path group. The genie constant uses test truth and is not a method.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"nmse_vs_snr.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
