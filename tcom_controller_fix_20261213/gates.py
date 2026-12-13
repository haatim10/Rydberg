"""Part A gates R1-R5. Writes reports/controller_fix/gates.json and gradient_balance.json."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import json
import re
import shutil
import sys
import time

import numpy as np
import torch

from sahure.train import load_model
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path
from .protocol import BASE, ROOT, REPORT, ARMS, ORIGINAL_ROOT, write_json, snr_bin_from_sigma2
from . import data as D
from . import train as T
from .model import FixedHankelEstimator, FixConfig, load_original_into_copy, smooth_shrink_p4
from sahure.math import smooth_shrink, hankel


def r1():
    """Copied forward == original forward for the three existing context30 checkpoints."""
    val, _ = D.load_set("original", "val")
    a, _ = D.paired_split(val, BASE["validation_mask_seed"])
    batch = a.batch(slice(0, 256))
    args = (batch.z.double(), batch.s.to(torch.complex128), batch.b.to(torch.complex128), batch.sigma2.double())
    worst = 0.0
    for seed in SEEDS:
        orig, ck = load_model(adaptive_path(seed), dtype=torch.float64)
        copy = load_original_into_copy(ck["model"])
        with torch.no_grad():
            g0, g1 = orig(*args), copy(*args)
        worst = max(worst, float((g1 - g0).abs().max() / g0.abs().max()))
    return dict(max_rel=worst, threshold=1e-12, passed=worst < 1e-12, batch="first 256 original validation cases")


def r2():
    """One epoch of the copied recipe (all flags off) vs the original logged epoch 1."""
    out = ROOT / "gates" / "r2_recipe_seed9101"
    if out.exists():
        shutil.rmtree(out)
    tick = time.perf_counter()
    state = T.run("recipe", 9101, epochs=1, out_root=out)
    seconds = time.perf_counter() - tick
    hist = json.loads((ORIGINAL_ROOT / "checkpoints/context30/seed_9101/em_adaptive_history.json").read_text())[0]
    manifest = json.loads((ORIGINAL_ROOT / "checkpoints/context30/seed_9101/manifest.json").read_text())
    ours = state["history"][0]
    rel_train = abs(ours["train_nll"] - hist["train_nll"]) / hist["train_nll"]
    rel_val = abs(ours["val_plain"] - hist["val30_nll"]) / hist["val30_nll"]
    ck0 = torch.load(ORIGINAL_ROOT / "checkpoints/context30/seed_9101/em_adaptive_best.pt",
                     map_location="cpu", weights_only=False)
    return dict(initial_state_matches=state["initial_state_sha256"] == manifest["initial_state_sha256"],
                epoch1_train_nll_ours=ours["train_nll"], epoch1_train_nll_original=hist["train_nll"],
                epoch1_val30_ours=ours["val_plain"], epoch1_val30_original=hist["val30_nll"],
                rel_train=rel_train, rel_val=rel_val, threshold=1e-6,
                passed=rel_train <= 1e-6 and rel_val <= 1e-6, epoch_seconds=ours["seconds"],
                total_seconds=seconds, original_platform="macOS arm64 (Apple M2)",
                this_platform=f"{sys.platform} {os.uname().machine}")


def r3():
    """Each flag changes something measurable on a fixed batch."""
    out = {}
    tr_m, _ = D.load_set("matched", "train")
    tr_o, _ = D.load_set("original", "train")
    # loss_balance: weights
    m = T.initialize_model(9101, ARMS["L3"], T.feature_constants("matched"))
    w = T.balance_weights(m, tr_m, 9101)
    out["loss_balance"] = dict(weights_by_snr=dict(zip(map(str, BASE["snrs"]), w.round(4).tolist())),
                               changed=bool(np.ptp(w) > 0.05))
    # path_mix: counts
    _, cm = D.load_set("matched", "train")
    _, co = D.load_set("original", "train")
    gm, go = D.condition_grid("matched"), D.condition_grid("original")
    def count(c, g):
        labels = np.array([str(g[int(i)]["L"]) for i in c])
        return {k: int((labels == k).sum()) for k in sorted(set(labels))}
    out["path_mix"] = dict(matched_counts=count(cm, gm), original_counts=count(co, go))
    # extra_noise_features: input dim and output
    consts = T.feature_constants("matched")
    a, b, _ = T.calibration_sample(tr_m, 9101, per_bin=4)
    base = T.initialize_model(9101, ARMS["L3-no-fix3"], {})
    extra = T.initialize_model(9101, ARMS["L3"], consts)
    with torch.no_grad():                      # make the controller output depend on its inputs
        for mdl in (base, extra):
            mdl.net[-1].weight.normal_(0, 0.5, generator=torch.Generator().manual_seed(1))
        ex_w = extra.net[0].weight.clone()
        extra.net[0].weight[:, :8] = base.net[0].weight
        extra.net[0].bias.copy_(base.net[0].bias)
        extra.net[-1].weight.copy_(base.net[-1].weight)
        g_base, g_extra = base(*a.args()), extra(*a.args())
    out["extra_noise_features"] = dict(input_dim_off=base.net[0].in_features, input_dim_on=extra.net[0].in_features,
                                       params_off=sum(p.numel() for p in base.parameters()),
                                       params_on=sum(p.numel() for p in extra.parameters()),
                                       feature_constants=consts,
                                       output_rel_change=float((g_extra - g_base).abs().max() / g_base.abs().max()))
    # shrink_p: shrink output
    h = hankel(torch.randn(4, 3, 32, dtype=torch.complex64, generator=torch.Generator().manual_seed(2)))
    c = torch.full((4, 3), 0.5)
    s2, _ = smooth_shrink(h, c)
    s4, _ = smooth_shrink_p4(h, c)
    sv, s2v, s4v = (torch.linalg.svdvals(x.to(torch.complex128)) for x in (h, s2, s4))
    scale = (h.abs().square().sum((-2, -1)) / 16).sqrt()[..., None].double()
    lam, t = sv / scale, 0.5
    exp4 = lam ** 5 / (lam ** 4 + t ** 4) * scale
    out["shrink_p"] = dict(rel_change_p4_vs_p2=float((s4 - s2).abs().max() / s2.abs().max()),
                           p4_matches_formula_max_rel=float(((s4v - exp4).abs() / exp4.clamp_min(1e-6)).max()))
    return out


def r4():
    """No truth: static grep of training-path files plus runtime record of loaded files."""
    files = [D.__file__, T.__file__, sys.modules[FixedHankelEstimator.__module__].__file__]
    bad = re.compile(r"make_anchor|truth=True|\['g'\]|\[\"g\"\]|\.G\b|G_true|g_true")
    hits = []
    for f in files:
        for n, line in enumerate(open(f), 1):
            if bad.search(line) and "simulate_observation" not in line and not line.strip().startswith(("#", '"""')):
                # simulate_observation may use the simulator's internal channel; it returns Z,S,B,sigma2 only
                hits.append(f"{os.path.basename(f)}:{n}: {line.strip()}")
    allowed_sim = [h for h in hits if "data.py" in h and "w.Z, w.S, w.B, w.sigma2" in h]
    hits = [h for h in hits if h not in allowed_sim]
    D.LOADED_FILES.clear()
    out = ROOT / "gates" / "r4_tiny"
    if out.exists():
        shutil.rmtree(out)
    # one validation pass + selection on the L3 recipe, plus the bank loads used by training
    T.run("L3", 9101, epochs=0, out_root=out)
    loaded = sorted(set(D.LOADED_FILES))
    sim_returns = D.simulate_observation(0, 1, dict(snr=0.0, rsr=12.0, L=2))
    return dict(grep_hits=hits, runtime_loaded_files=loaded,
                runtime_ok=set(loaded) <= {"z", "s", "b", "sigma2", "conditions"},
                simulator_returns=len(sim_returns), passed=not hits and set(loaded) <= {"z", "s", "b", "sigma2", "conditions"})


def r5():
    """Per-bin loss and gradient shares before (current recipe) and after (loss_balance)."""
    res = {}
    tr_o, _ = D.load_set("original", "train")
    tr_m, _ = D.load_set("matched", "train")
    ones = np.ones(len(BASE["snrs"]))
    # before: the current recipe at initialization and at its trained checkpoint, original bank
    m0 = T.initialize_model(9101, ARMS["recipe"], {})
    a, b, bins = T.calibration_sample(tr_o, 9101, offset=64)
    res["before_recipe_init_seed9101"] = T.bin_shares(m0, a, b, bins, ones)
    ck = torch.load(adaptive_path(9101), map_location="cpu", weights_only=False)
    trained = FixedHankelEstimator(FixConfig())
    trained.load_state_dict(ck["model"])
    res["before_L0_trained_seed9101"] = T.bin_shares(trained, a, b, bins, ones)
    consts = T.feature_constants("matched")
    for seed in BASE["seeds"]:
        m = T.initialize_model(seed, ARMS["L3"], consts)
        w = T.balance_weights(m, tr_m, seed)                     # measured on cases 0-63 per bin
        a, b, bins = T.calibration_sample(tr_m, seed, offset=64)  # disjoint check sample
        res[f"L3_seed{seed}_unweighted"] = T.bin_shares(m, a, b, bins, ones)
        res[f"L3_seed{seed}_weighted"] = dict(T.bin_shares(m, a, b, bins, w), weights=w.tolist())
    spreads = [res[f"L3_seed{s}_weighted"]["grad_spread"] for s in BASE["seeds"]]
    return res, dict(max_after_spread=max(spreads), threshold=2.0, passed=max(spreads) <= 2.0,
                     before_spread_init=res["before_recipe_init_seed9101"]["grad_spread"],
                     before_spread_trained=res["before_L0_trained_seed9101"]["grad_spread"])


def main():
    torch.set_num_threads(1)
    REPORT.mkdir(parents=True, exist_ok=True)
    gates = {}
    t0 = time.perf_counter()
    gates["R1"] = r1(); print("R1", gates["R1"], flush=True)
    gates["R3"] = r3(); print("R3", json.dumps(gates["R3"])[:600], flush=True)
    gates["R4"] = r4(); print("R4", gates["R4"], flush=True)
    balance, gates["R5"] = r5(); print("R5", gates["R5"], flush=True)
    write_json(REPORT / "gradient_balance.json", balance)
    gates["R2"] = r2(); print("R2", gates["R2"], flush=True)
    gates["runtime_s"] = time.perf_counter() - t0
    write_json(REPORT / "gates.json", gates)


if __name__ == "__main__":
    main()
