"""Part D: tables, decision rule, CSV and figures from reports/oracle_tau/cache."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import OUT, CACHE, REFS, SNRS, LOW_SNRS, PATHS, DRAWS, TEST_SEED, SEEDS
from oracle import GRAD_SUBSET

NB = 2000
RNG_SEED = 12345
PATH_OF = np.repeat(np.arange(3), DRAWS)
PATH_NAME = np.array(["2", "4", "random 3-7"])


def db(err, en):
    return 10 * np.log10(np.asarray(err) / en)


def pooled_db(err, en, paths):
    """Fig. 2 statistic for any subset: pool within path setting, dB, mean over paths."""
    return np.mean([10 * np.log10(err[paths == p].sum() / en[paths == p].sum()) for p in range(3)])


def boot_median(diff, paths, rng):
    """Median and 95% percentile CI, resampling realizations stratified by path."""
    groups = [np.flatnonzero(paths == p) for p in range(3)]
    stats = np.empty(NB)
    for i in range(NB):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        stats[i] = np.median(diff[idx])
    return float(np.median(diff)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def boot_pooled(fn, n_paths, paths, rng):
    """CI for a pooled (Fig. 2) statistic fn(idx)."""
    groups = [np.flatnonzero(paths == p) for p in range(3)]
    full = fn(np.arange(len(paths)))
    stats = np.empty(NB)
    for i in range(NB):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        stats[i] = fn(idx)
    return float(full), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def beats(d, m):
    med, lo, hi = d
    return med <= -m and hi < 0


def load(ref, snr):
    z = np.load(CACHE / f"{ref:g}_{snr:g}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def main():
    rng = np.random.default_rng(RNG_SEED)
    rows = []          # per-trial CSV rows
    table = {}
    verdicts = {}
    curves = {}
    cfig = {}
    stage_c = {}
    meta = {}
    for ref in REFS:
        for snr in SNRS:
            d = load(ref, snr)
            key = f"{ref}/{snr:g}"
            en = d["energy"]
            grid = d["grid"]
            cands = np.r_[grid, np.nan]
            J = len(cands)
            arms = {a: d[f"fit_{a}"] for a in ("L", "Ofix", "Oreal", "Ouser", "Ostage", "Fp4", "Fhard")}
            refs = {"Sparse+EM": d["ref_sparse"], "HS-GS": d["ref_hsgs"], "EM-GS": d["ref_emgs"]}
            obm = np.minimum.reduce([arms[a] for a in ("Ofix", "Oreal", "Ouser", "Ostage")])  # (3,144)
            arms["Obest-"] = obm
            has_grad = "Ograd" in d
            # ---------- Fig. 2 statistic table (all fits, 144 realizations)
            t = {}
            for a, e in arms.items():
                t[a] = float(np.mean([pooled_db(e[f], en, PATH_OF) for f in range(3)]))
            for a, e in refs.items():
                t[a] = pooled_db(e, en, PATH_OF)
            # primary population: seed 0, O-grad subset
            sub = GRAD_SUBSET
            psub = PATH_OF[sub]
            if has_grad:
                obest0 = np.minimum(obm[0, sub], d["Ograd"])
                t["Ograd (seed0, n=100)"] = pooled_db(d["Ograd"], en[sub], psub)
                t["Obest (seed0, n=100)"] = pooled_db(obest0, en[sub], psub)
                t["L (seed0, n=100)"] = pooled_db(arms["L"][0, sub], en[sub], psub)
                t["Sparse+EM (n=100)"] = pooled_db(refs["Sparse+EM"][sub], en[sub], psub)
                meta[key] = dict(ograd_fail_rate=float(d["Ograd_failed"].mean()),
                                 ograd_min_rel_gap=float(d["Ograd_min_rel_gap"]))
            # ---------- paired per-trial medians (dB), CIs
            dd = {}
            fitavg = lambda e: db(e, en).mean(0)          # fit-averaged per-realization dB
            sp = db(refs["Sparse+EM"], en)
            sec = dict(L=fitavg(arms["L"]), Ob=fitavg(obm), Ofix=fitavg(arms["Ofix"]),
                       Oreal=fitavg(arms["Oreal"]))
            dd["secondary: L - Obest-"] = boot_median(sec["L"] - sec["Ob"], PATH_OF, rng)
            dd["secondary: Obest- - Sparse"] = boot_median(sec["Ob"] - sp, PATH_OF, rng)
            dd["secondary: L - Sparse"] = boot_median(sec["L"] - sp, PATH_OF, rng)
            dd["Ofix - Oreal"] = boot_median(sec["Ofix"] - sec["Oreal"], PATH_OF, rng)
            dd["Ofix - L"] = boot_median(sec["Ofix"] - sec["L"], PATH_OF, rng)
            if has_grad:
                L0, O0, S0 = db(arms["L"][0, sub], en[sub]), db(obest0, en[sub]), sp[sub]
                dd["primary: L - Obest"] = boot_median(L0 - O0, psub, rng)
                dd["primary: Obest - Sparse"] = boot_median(O0 - S0, psub, rng)
                dd["primary: L - Sparse"] = boot_median(L0 - S0, psub, rng)
                dd["primary: Fp4 - Obest"] = boot_median(db(arms["Fp4"][0, sub], en[sub]) - O0, psub, rng)
                dd["primary: Fhard - Obest"] = boot_median(db(arms["Fhard"][0, sub], en[sub]) - O0, psub, rng)
                dd["primary: Fp4 - Oreal"] = boot_median(db(arms["Fp4"][0, sub], en[sub]) - db(arms["Oreal"][0, sub], en[sub]), psub, rng)
                dd["primary: Fhard - Oreal"] = boot_median(db(arms["Fhard"][0, sub], en[sub]) - db(arms["Oreal"][0, sub], en[sub]), psub, rng)
                dd["primary: L - Oreal"] = boot_median(L0 - db(arms["Oreal"][0, sub], en[sub]), psub, rng)
                dd["primary: L - Ograd"] = boot_median(L0 - db(d["Ograd"], en[sub]), psub, rng)
                dd["share of trials where L < Obest (primary)"] = float(np.mean(L0 < O0))
            # captured fraction with the Fig. 2 statistic (all fits), CI by bootstrap
            def pooled_all(name, idx):
                return np.mean([pooled_db(arms[name][f][idx], en[idx], PATH_OF[idx]) for f in range(3)])
            def capture(idx):
                fx, L_, rl = pooled_all("Ofix", idx), pooled_all("L", idx), pooled_all("Oreal", idx)
                return (fx - L_) / (fx - rl)
            dd["Fig2-stat: Ofix - Oreal"] = boot_pooled(lambda i: pooled_all("Ofix", i) - pooled_all("Oreal", i), 3, PATH_OF, rng)
            dd["Fig2-stat: Ofix - L"] = boot_pooled(lambda i: pooled_all("Ofix", i) - pooled_all("L", i), 3, PATH_OF, rng)
            dd["Fig2-stat: L - Obest-"] = boot_pooled(lambda i: pooled_all("L", i) - pooled_all("Obest-", i), 3, PATH_OF, rng)
            dd["captured fraction (Fig2-stat)"] = boot_pooled(capture, 3, PATH_OF, rng)
            table[key] = dict(nmse_db=t, paired=dd)
            # ---------- decision rule (primary)
            if snr in LOW_SNRS:
                a = dd["primary: Obest - Sparse"]; lsp = dd["primary: L - Sparse"]
                lob = dd["primary: L - Obest"]
                obl = (-lob[0], -lob[2], -lob[1])             # Obest - L
                if beats(a, 0.2) and not beats(lsp, 0):
                    v = "controller-limited"
                elif beats(obl, 0.3) and not beats(a, 0.2):
                    v = "both"
                else:
                    v = "filter-limited"
                flag = "L already beats Sparse+EM" if beats(lsp, 0) else ""
                # secondary
                a2 = dd["secondary: Obest- - Sparse"]; l2 = dd["secondary: L - Sparse"]
                lob2 = dd["secondary: L - Obest-"]; obl2 = (-lob2[0], -lob2[2], -lob2[1])
                if beats(a2, 0.2) and not beats(l2, 0):
                    v2 = "controller-limited"
                elif beats(obl2, 0.3) and not beats(a2, 0.2):
                    v2 = "both"
                else:
                    v2 = "filter-limited"
                verdicts[key] = dict(primary=v, secondary=v2, flag=flag)
            curves[key] = t
            # ---------- chosen c
            Lc = d["fit_L_c"]                                   # (3, T, 144, K)
            ctrl_med = np.median(Lc, axis=(1, 3))               # (3, 144) per realization
            oidx = d["fit_Oreal_idx"]                           # (3, 144)
            real_c = np.where(oidx == J - 1, np.nan, cands[np.minimum(oidx, J - 1)])
            cfig[key] = dict(ctrl=ctrl_med.ravel(), oreal=real_c.ravel(),
                             oreal_identity=float(np.mean(oidx == J - 1)),
                             ofix=[float(cands[i]) if i < J - 1 else None for i in d["fit_Ofix_idx"]])
            sidx = d["fit_Ostage_idx"]                          # (3, 144, T)
            stage_c[key] = dict(
                ostage=np.where(sidx == J - 1, np.nan, cands[np.minimum(sidx, J - 1)]),
                ograd=d.get("Ograd_c"),                         # (T, 100, K)
                ctrl=Lc[0])
            # ---------- CSV rows
            def add(arm, rseed, err, extra=None, ids=None):
                ids = np.arange(144) if ids is None else ids
                for n, i in enumerate(ids):
                    r = dict(reference_db=ref, snr_db=snr, realization_id=int(i),
                             path_setting=PATH_NAME[PATH_OF[i]], local_draw=int(i % DRAWS),
                             test_seed=TEST_SEED, receiver_seed=rseed, arm=arm,
                             nmse_db=float(db(err[n], en[i])))
                    if extra:
                        r.update({k: v[n] for k, v in extra.items()})
                    rows.append(r)
            cval = lambda idx: np.where(idx == J - 1, "identity",
                                        np.char.mod("%.6g", cands[np.minimum(idx, J - 1)]))
            for f, rs in enumerate(SEEDS):
                add("L", rs, arms["L"][f], {"c": np.char.mod("%.6g", ctrl_med[f]),
                    **{f"c_stage{s}": np.char.mod("%.6g", np.median(Lc[f, s], -1)) for s in range(10)},
                    **{f"c_user{u}": np.char.mod("%.6g", np.median(Lc[f, :, :, u], 0)) for u in range(3)}})
                add("O-fix (genie)", rs, arms["Ofix"][f], {"c": cval(np.full(144, d["fit_Ofix_idx"][f]))})
                add("O-real (genie)", rs, arms["Oreal"][f], {"c": cval(oidx[f])})
                uix = d["fit_Ouser_idx"][f]
                add("O-user (genie)", rs, arms["Ouser"][f], {f"c_user{u}": cval(uix[:, u]) for u in range(3)})
                add("O-stage (genie)", rs, arms["Ostage"][f], {f"c_stage{s}": cval(sidx[f][:, s]) for s in range(10)})
                add("O-best- (genie, no O-grad)", rs, obm[f])
                add("F-p4 (genie filter probe)", rs, arms["Fp4"][f], {"c": cval(d["fit_Fp4_idx"][f])})
                add("F-hard (genie filter probe)", rs, arms["Fhard"][f], {"rank": d["fit_Fhard_rank"][f].astype(str)})
            if has_grad:
                gc = d["Ograd_c"]
                add("O-grad (genie)", SEEDS[0], d["Ograd"],
                    {"failed": d["Ograd_failed"].astype(str),
                     **{f"c_stage{s}": np.char.mod("%.6g", np.median(gc[s], -1)) for s in range(10)},
                     **{f"c_user{u}": np.char.mod("%.6g", np.median(gc[:, :, u], 0)) for u in range(3)}},
                    ids=sub)
                add("O-best (genie)", SEEDS[0], obest0, ids=sub)
            for a, e in refs.items():
                add(a, -1, e)
            meta.setdefault(key, {}).update(
                extensions=json.loads(str(d["extensions"])), edge_lo=float(d["edge_lo"]),
                edge_hi=float(d["edge_hi"]), runtime_s=float(d["runtime"]),
                timing=json.loads(str(d["timing"])), grid_min=float(grid[0]), grid_max=float(grid[-1]))

    import csv
    cols = ["reference_db", "snr_db", "realization_id", "path_setting", "local_draw", "test_seed",
            "receiver_seed", "arm", "nmse_db", "c", "rank", "failed"] + \
           [f"c_user{u}" for u in range(3)] + [f"c_stage{s}" for s in range(10)]
    with open(OUT / "per_trial.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tally = {}
    for v in verdicts.values():
        tally[v["primary"]] = tally.get(v["primary"], 0) + 1
    top, n = max(tally.items(), key=lambda kv: kv[1])
    overall = top if n >= 5 else "mixed"
    (OUT / "results.json").write_text(json.dumps(dict(table=table, verdicts=verdicts,
        overall=overall, tally=tally, meta=meta), indent=2, default=float) + "\n")
    figures(curves, cfig, stage_c)
    print(json.dumps(dict(verdicts=verdicts, overall=overall, tally=tally), indent=1))


# ------------------------------------------------------------------ figures
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRIDC = "#191919", "#666666", "#e5e5e5"


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "svg.fonttype": "none"})


def figures(curves, cfig, stage_c):
    style()
    snr = np.array(SNRS)
    # (a) NMSE vs SNR
    spec = [("L", "Learned receiver (L)", BLUE, "o", "-"),
            ("Sparse+EM", "Sparse + EM", ORANGE, "D", "-"),
            ("HS-GS", "One-sweep HS-GS", MAGENTA, "s", "-"),
            ("Ofix", "O-fix (genie)", AQUA, "v", (0, (4, 2))),
            ("Oreal", "O-real (genie)", AQUA, "^", (0, (4, 2))),
            ("Obest-", "O-best, no O-grad (genie)", AQUA, "*", (0, (4, 2))),
            ("Fp4", "F-p4 (genie filter probe)", YELLOW, "P", (0, (1, 1.5))),
            ("Fhard", "F-hard (genie filter probe)", YELLOW, "X", (0, (1, 1.5)))]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=(1.25, 1)))
    for j, ref in enumerate(REFS):
        ax, dx = axes[0, j], axes[1, j]
        sp = np.array([curves[f"{ref}/{s:g}"]["Sparse+EM"] for s in SNRS])
        for k, lab, col, mk, ls in spec:
            y = np.array([curves[f"{ref}/{s:g}"][k] for s in SNRS])
            kw = dict(color=col, marker=mk, ls=ls, lw=2, ms=7, mec="white", mew=0.8)
            ax.plot(snr, y, label=lab, **kw)
            if k != "HS-GS":
                dx.plot(snr, y - sp, **kw)
        yb = np.array([curves[f"{ref}/{s:g}"].get("Obest (seed0, n=100)", np.nan) for s in SNRS])
        sb = np.array([curves[f"{ref}/{s:g}"].get("Sparse+EM (n=100)", np.nan) for s in SNRS])
        kw = dict(color=AQUA, marker="*", ls="none", ms=13, mfc="none", mew=1.4)
        ax.plot(snr, yb, label="O-best incl. O-grad (genie; fit 9101, n=100)", **kw)
        dx.plot(snr, yb - sb, **kw)
        ax.set_title(f"Reference {ref} dB", fontweight="bold")
        dx.set_xlabel("SNR (dB)")
        dx.axhline(0, color=INK2, lw=1)
        for a in (ax, dx):
            a.grid(axis="y", color=GRIDC, lw=0.8)
            a.set_xticks(snr)
    axes[0, 0].set_ylabel("NMSE (dB), Fig. 2 statistic")
    axes[1, 0].set_ylabel("Difference vs. Sparse + EM (dB)\nbelow 0 = better than Sparse + EM")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, -0.045, "Genie arms choose the threshold with the true channel; they are diagnostics, not methods. "
             "Same 144 realizations per point; learned and genie arms average three frozen fits.\n"
             "Open stars: O-best including O-grad, fit 9101 on the 100-realization subset, compared with Sparse + EM on the same subset.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_a_nmse_vs_snr.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "fig_a_nmse_vs_snr.svg", bbox_inches="tight")
    plt.close(fig)

    # (b) chosen c vs SNR
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, ref in zip(axes, REFS):
        for name, lab, col, mk, off in (("ctrl", "Controller c (median over stages, users)", BLUE, "o", -0.25),
                                         ("oreal", "O-real c (genie)", AQUA, "^", 0.25)):
            q = np.array([np.nanpercentile(cfig[f"{ref}/{s:g}"][name], [25, 50, 75]) for s in SNRS])
            ax.errorbar(snr + off, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=col,
                        marker=mk, ms=7, lw=2, capsize=3, label=lab, ls="-" if name == "ctrl" else (0, (4, 2)))
        ax.set_yscale("log")
        ax.set_title(f"Reference {ref} dB", fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snr)
        ax.grid(axis="y", color=GRIDC, lw=0.8)
    axes[0].set_ylabel(r"c = $\tau$ / s (median, IQR)")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.text(0.01, -0.03, "IQR over realizations and fits. O-real 'identity' picks (filter skipped) are excluded; their share is in the report.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_b_chosen_c.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "fig_b_chosen_c.svg", bbox_inches="tight")
    plt.close(fig)

    # (c) per-stage c
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    st = np.arange(10)
    for i, s in enumerate((-10.0, 5.0)):
        for j, ref in enumerate(REFS):
            ax = axes[i, j]
            sc = stage_c[f"{ref}/{s:g}"]
            series = [("Controller (fit 9101)", sc["ctrl"], BLUE, "o", "-", -0.15)]
            series.append(("O-stage (genie, fit 9101)", sc["ostage"][0].T, AQUA, "^", (0, (4, 2)), 0.0))
            if sc["ograd"] is not None:
                series.append(("O-grad (genie, fit 9101, n=100)", sc["ograd"], YELLOW, "P", (0, (1, 1.5)), 0.15))
            for lab, arr, col, mk, ls, off in series:
                a = arr.reshape(10, -1)
                q = np.nanpercentile(a, [25, 50, 75], axis=1)
                ax.errorbar(st + off, q[1], yerr=[q[1] - q[0], q[2] - q[1]], color=col, marker=mk,
                            ls=ls, lw=2, ms=6, capsize=3, label=lab)
            ax.set_yscale("log")
            ax.set_title(f"SNR {s:g} dB · reference {ref} dB", fontweight="bold")
            ax.grid(axis="y", color=GRIDC, lw=0.8)
            if i == 1:
                ax.set_xlabel("Stage index t")
            if j == 0:
                ax.set_ylabel(r"c = $\tau$ / s (median, IQR)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    fig.text(0.01, -0.01, "Medians and IQRs over realizations (and users for controller and O-grad). "
             "O-stage identity picks are excluded from its quantiles.", fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_c_stage_c.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "fig_c_stage_c.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
