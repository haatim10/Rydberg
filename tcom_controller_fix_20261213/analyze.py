"""Tables, paired bootstrap intervals, success rule and figures for the controller fix."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tcom_controller_fix_20261213.protocol import ROOT, REPORT, TEST, ARM_ORDER, write_json  # noqa: E402

NB = 2000
SEEDS = (9101, 9102, 9103)
OUT = Path(REPORT)
Z = np.load(Path(ROOT) / "test/test_errors.npz")
RUN = json.loads((Path(ROOT) / "test/test_run.json").read_text())
n = TEST["draws_per_path"]
path_of = np.repeat(np.arange(3), n)
groups = [np.flatnonzero(path_of == g) for g in range(3)]
rng = np.random.default_rng(20261213401)
BOOTS = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(NB)]
FULL = np.arange(3 * n)
NEW = [a for a in ARM_ORDER if a in RUN["arms"]]
ARMS = ["L0"] + NEW + ["T", "SparseEM", "HSGS", "EMGS"]
GENIE = json.loads((REPO / "reports/pilot_calibrated_tau/results.json").read_text())


def key(r, s):
    return f"{r:g}/{s:g}"


def get(k, arm):
    name = f"{k}|{arm}"
    return Z[name] if name in Z.files else None


def pooled(err, en, idx):
    return float(np.mean([10 * np.log10(err[idx][path_of[idx] == g].sum() / en[idx][path_of[idx] == g].sum())
                          for g in range(3)]))


def stat(arr, en, idx):
    if arr.ndim == 1:
        return pooled(arr, en, idx)
    return float(np.mean([pooled(a, en, idx) for a in arr]))


def per_case_db(arr, en):
    a = arr if arr.ndim == 2 else arr[None]
    return np.mean(10 * np.log10(a / en), axis=0)


def setting(k):
    en = get(k, "energy")
    arms = {a: get(k, a) for a in ARMS if get(k, a) is not None}
    nm = {a: stat(v, en, FULL) for a, v in arms.items()}
    bs = {a: np.array([stat(v, en, b) for b in BOOTS]) for a, v in arms.items()}
    pc = {a: per_case_db(v, en) for a, v in arms.items()}

    def diff(a, b):
        d = bs[a] - bs[b]
        return [nm[a] - nm[b], float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

    def med(a, b):
        d = pc[a] - pc[b]
        m = np.array([np.median(d[i]) for i in BOOTS])
        return [float(np.median(d)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    pairs = [("L3", "T"), ("L0", "T"), ("SparseEM", "T"), ("L3", "L0"), ("L3", "SparseEM"), ("T", "L0"), ("T", "SparseEM"), ("L0", "SparseEM")]
    pairs += [(a, "L3") for a in NEW if a != "L3"] + [(a, "T") for a in NEW if a != "L3"]
    out = dict(nmse_db=nm, pooled={}, median={})
    for a, b in pairs:
        if a in nm and b in nm:
            out["pooled"][f"{a} - {b}"] = diff(a, b)
            out["median"][f"{a} - {b}"] = med(a, b)
    cs = {}
    for a in ["L0"] + NEW:
        c = get(k, a + ":c")
        cs[a] = dict(median=float(np.median(c)), q25=float(np.percentile(c, 25)), q75=float(np.percentile(c, 75)))
    out["c"] = cs
    return out


def verdict(res):
    beats, worse02, worse05, rows = 0, 0, 0, []
    for r in TEST["refs"]:
        for s in TEST["snrs_main"]:
            d = res[key(r, s)]["pooled"]["L3 - T"]
            b = d[0] < 0 and d[2] < 0
            w2 = d[0] > 0.2 and d[1] > 0
            w5 = d[0] > 0.5 and d[1] > 0
            beats += b; worse02 += w2; worse05 += w5
            rows.append(dict(setting=key(r, s), diff=d, beats=b, worse_02=w2, worse_05=w5))
    if beats >= 12 and worse02 == 0:
        v = "Clear win"
    elif 7 <= beats <= 11 and worse05 == 0:
        v = "Partial"
    else:
        v = "No win"
    return dict(verdict=v, beats=beats, worse_than_0p2=worse02, worse_than_0p5=worse05, rows=rows)


def secondary(res):
    vs_sparse = []
    for r in TEST["refs"]:
        for s in (-10, -5, 0, 5):
            d = res[key(r, s)]["pooled"]["L3 - SparseEM"]
            vs_sparse.append(dict(setting=key(r, s), diff=d,
                                  outcome="win" if d[2] < 0 else ("loss" if d[1] > 0 else "tie")))
    vs_l0 = []
    for r in TEST["refs"]:
        for s in (10, 15):
            d = res[key(r, s)]["pooled"]["L3 - L0"]
            vs_l0.append(dict(setting=key(r, s), diff=d, flag=bool(d[0] > 0.1)))
    c10 = {str(r): dict(L0=res[key(r, -10)]["c"]["L0"]["median"], L3=res[key(r, -10)]["c"]["L3"]["median"],
                        genie_constant=float(np.mean(GENIE[key(r, -10)]["genie_c"])))
           for r in TEST["refs"]}
    return dict(L3_vs_sparse_low_snr=vs_sparse,
                wins_or_ties=sum(x["outcome"] != "loss" for x in vs_sparse),
                wins=sum(x["outcome"] == "win" for x in vs_sparse),
                L3_vs_L0_high_snr=vs_l0, c_at_minus10=c10)


def p1_check(res):
    pred = {-10: -0.10, -5: -0.25, 0: -0.10, 5: -0.10, 10: -0.05, 15: 0.00}
    obs = {s: float(np.mean([res[key(r, s)]["pooled"]["L3 - T"][0] for r in TEST["refs"]])) for s in pred}
    mean18 = float(np.mean([res[key(r, s)]["pooled"]["L3 - T"][0] for r in TEST["refs"] for s in pred]))
    miss = sum(abs(obs[s] - pred[s]) > 0.3 for s in pred)
    return dict(predicted=pred, observed=obs, mean_18=mean18, misses_over_0p3=miss,
                held=bool(mean18 < 0 and miss < 3))


def p3_check(res):
    deg = {}
    for a in NEW:
        if a.startswith("L3-no-"):
            deg[a] = float(np.mean([res[key(r, s)]["pooled"][f"{a} - L3"][0]
                                    for r in TEST["refs"] for s in TEST["snrs_main"]]))
    if not deg:
        return None
    top = max(deg, key=deg.get)
    return dict(mean_degradation=deg, largest=top, held=top == "L3-no-fix1")


def table(res):
    ci = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    extra = [a for a in NEW if a != "L3"]
    head = ["Ref/SNR", "L0", "L3"] + extra + ["T", "Sparse+EM", "HS-GS", "EM-GS", "L3 − T", "L3 − L0", "L3 − Sparse+EM"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in TEST["refs"]:
        for s in TEST["snrs_main"]:
            x = res[key(r, s)]
            nm, p = x["nmse_db"], x["pooled"]
            cells = [key(r, s)] + [f"{nm[a]:.2f}" for a in ["L0", "L3"] + extra + ["T", "SparseEM", "HSGS", "EMGS"]]
            cells += [ci(p["L3 - T"]), ci(p["L3 - L0"]), ci(p["L3 - SparseEM"])]
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Ablations and L3-p4 against L3 (figure statistic, dB; positive = worse than L3):", ""]
    head2 = ["Ref/SNR"] + [f"{a} − L3" for a in extra] + [f"{a} − T" for a in extra]
    lines += ["| " + " | ".join(head2) + " |", "|" + "---|" * len(head2)]
    for r in TEST["refs"]:
        for s in TEST["snrs_main"]:
            p = res[key(r, s)]["pooled"]
            lines.append("| " + " | ".join([key(r, s)] + [ci(p[f"{a} - L3"]) for a in extra]
                                           + [ci(p[f"{a} - T"]) for a in extra]) + " |")
    lines += ["", "Per-trial median differences (dB, 95% bootstrap CI):", "",
              "| Ref/SNR | L3 − T | L3 − L0 | L3 − Sparse+EM |", "|---|---|---|---|"]
    for r in TEST["refs"]:
        for s in TEST["snrs_main"]:
            m = res[key(r, s)]["median"]
            lines.append(f"| {key(r, s)} | {ci(m['L3 - T'])} | {ci(m['L3 - L0'])} | {ci(m['L3 - SparseEM'])} |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")


STYLE = {"L0": ("#7f7f7f", "-", "o"), "L3": ("#1f77b4", "-", "s"), "L3-no-fix1": ("#9467bd", ":", "v"),
         "L3-no-fix2": ("#8c564b", ":", "^"), "L3-no-fix3": ("#e377c2", ":", "<"), "L3-p4": ("#17becf", "-.", "D"),
         "T": ("#d62728", "--", "x"), "SparseEM": ("#2ca02c", "-", "P"), "HSGS": ("#bcbd22", "-", "*")}
LABEL = {"L0": "L0 (current learned)", "L3": "L3 (three fixes)", "T": "T (pilot-calibrated schedule)",
         "SparseEM": "Sparse + EM", "HSGS": "HS-GS (1 sweep)", "L3-p4": "L3-p4 (sharper shrinker)"}


def fig_nmse(res):
    snrs = TEST["snrs_figure"]
    show = ["L0", "L3"] + (["L3-p4"] if "L3-p4" in NEW else []) + ["T", "SparseEM", "HSGS"]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.3]))
    for j, r in enumerate(TEST["refs"]):
        for a in show:
            xs = [s for s in snrs if a in res[key(r, s)]["nmse_db"]]
            col, ls, mk = STYLE[a]
            ax[0, j].plot(xs, [res[key(r, s)]["nmse_db"][a] for s in xs], ls=ls, marker=mk, color=col,
                          ms=4, lw=1.4, label=LABEL.get(a, a))
        ax[0, j].set_title(f"reference {r} dB")
        ax[0, j].grid(alpha=.3)
        for a in ["L0", "L3"] + (["L3-p4"] if "L3-p4" in NEW else []) + ["SparseEM"]:
            pk = f"{a} - T"
            xs = TEST["snrs_main"]
            d = np.array([res[key(r, s)]["pooled"][pk] for s in xs])
            col, ls, mk = STYLE[a]
            off = {"L0": -.45, "L3": -.15, "L3-p4": .15, "SparseEM": .45}[a]
            ax[1, j].errorbar(np.array(xs) + off, d[:, 0], yerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]],
                              color=col, marker=mk, ms=4, ls="none", capsize=2, label=LABEL.get(a, a))
        ax[1, j].axhline(0, color=STYLE["T"][0], lw=1, ls="--")
        ax[1, j].grid(alpha=.3)
        ax[1, j].set_xlabel("SNR (dB)")
    ax[0, 0].set_ylabel("NMSE (dB)")
    ax[1, 0].set_ylabel("difference from T (dB)\nbelow 0 = better than T")
    ax[0, 0].legend(fontsize=8)
    ax[1, 0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fig_a_nmse_vs_snr.{ext}", dpi=160)


def fig_c(res):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    xs = TEST["snrs_main"]
    for j, r in enumerate(TEST["refs"]):
        for a, off in (("L0", -.3), ("L3", .3)):
            m = [res[key(r, s)]["c"][a] for s in xs]
            med = np.array([v["median"] for v in m])
            ax[j].errorbar(np.array(xs) + off, med, yerr=[med - [v["q25"] for v in m], [v["q75"] for v in m] - med],
                           color=STYLE[a][0], marker=STYLE[a][2], capsize=2, label=f"{a} controller (median, IQR)")
        ax[j].plot(xs, [np.mean(GENIE[key(r, s)]["genie_c"]) for s in xs], "k--", marker="o", mfc="none",
                   label="genie constant (pilot report)")
        ax[j].plot(xs, [GENIE[key(r, s)]["selected_c"] for s in xs], color=STYLE["T"][0], ls=":", marker="x",
                   label="T (pilot-calibrated)")
        ax[j].set_yscale("log")
        ax[j].set_title(f"reference {r} dB")
        ax[j].set_xlabel("SNR (dB)")
        ax[j].grid(alpha=.3, which="both")
    ax[0].set_ylabel("filter strength c = τ / s")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fig_b_controller_c.{ext}", dpi=160)


def curves():
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a in NEW:
        for s in SEEDS:
            h = json.loads((Path(ROOT) / "checkpoints" / a / f"seed_{s}" / "history.json").read_text())
            st = json.loads((Path(ROOT) / "checkpoints" / a / f"seed_{s}" / "status.json").read_text())
            for e in h:
                rows.append(dict(arm=a, seed=s, **e, best_epoch=st["best_epoch"]))
            ep = [e["epoch"] for e in h]
            col, ls, _ = STYLE[a]
            ax[0].plot(ep, [e["train_nll"] for e in h], color=col, ls=ls, lw=1, label=a if s == SEEDS[0] else None)
            s0 = h[0]["selection_score"]
            ax[1].plot(ep, [1e3 * (e["selection_score"] - s0) for e in h], color=col, ls=ls, lw=1)
            ax[1].plot(st["best_epoch"], 1e3 * (st["best_score"] - s0), "o", color=col, ms=4)
    ax[0].set_title("training NLL (unweighted)")
    ax[1].set_title("selection score minus its epoch-1 value (x1e-3)\n(validation NLL; balanced except no-fix1); dot = selected epoch")
    for x in ax:
        x.set_xlabel("epoch")
        x.grid(alpha=.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fig_c_training_curves.{ext}", dpi=160)
    with open(OUT / "training_curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    keys = [key(r, s) for r in TEST["refs"] for s in TEST["snrs_figure"]]
    res = {k: setting(k) for k in keys}
    summary = dict(success_rule=verdict(res), secondary=secondary(res), P1=p1_check(res), P3=p3_check(res),
                   selection=RUN["selection"], arms=RUN["arms"])
    write_json(OUT / "results.json", dict(summary=summary, settings=res))
    table(res)
    fig_nmse(res)
    fig_c(res)
    curves()
    print(json.dumps({k: v for k, v in summary.items() if k != "selection"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
