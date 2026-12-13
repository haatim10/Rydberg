"""Part C: genie (true-channel) threshold arms, filter probes and references.

Usage: python oracle.py [--time-only] [--settings ref/snr ...] [--workers 4]
Writes reports/oracle_tau/cache/<ref>_<snr>.npz per setting.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from core import (OUT, CACHE, SEEDS, REFS, SNRS, LOW_SNRS, GRID, PATHS, DRAWS, TEST_SEED,
                  load_models, setting_data, context, run, stage, sq_error, energy, fig2_stat)

T, K = 10, 3
GRAD_SUBSET = np.r_[0:33, 48:81, 96:130]          # 100 realizations, balanced 33/33/34
assert len(GRAD_SUBSET) == 100
EDGE_FRACTION = 0.05


def init_worker():
    global MODELS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODELS = load_models()
    for m in MODELS:
        m.requires_grad_(False)     # in-memory only: no parameter gradients are needed


def grid_values(grid):
    """Candidate list: grid c values followed by identity (encoded as NaN)."""
    return np.r_[grid, np.nan]


def expand_c(cands, B, ident_index):
    """Rows realization-major: row i*J + j uses candidate j for every user."""
    J = len(cands)
    c = torch.tensor(np.nan_to_num(cands, nan=1.0), dtype=torch.float64).repeat(B)[:, None].expand(-1, K)
    ident = torch.zeros(B * J, K, dtype=torch.bool)
    ident[ident_index::J] = True
    return c.contiguous(), ident


def per_real_errors(model, ctx, truth, cands, shrink="smooth"):
    """Error (B, J) when every user and stage uses candidate j."""
    B, J = len(truth), len(cands)
    rctx = ctx.repeat(J)
    c, ident = expand_c(cands, B, J - 1)
    g = run(model, rctx, c=c, identity=ident, shrink=shrink)
    return sq_error(g, truth.repeat_interleave(J, 0)).reshape(B, J)


def o_user(model, ctx, truth, cands, start_idx, passes=2):
    """Coordinate descent over users, constant over stages."""
    B, J = len(truth), len(cands)
    vals = torch.tensor(np.nan_to_num(cands, nan=1.0), dtype=torch.float64)
    isid = torch.tensor(np.isnan(cands))
    idx = torch.tensor(start_idx)[:, None].repeat(1, K)         # (B, K)
    rctx = ctx.repeat(J)
    rtruth = truth.repeat_interleave(J, 0)
    err = None
    for _ in range(passes):
        for u in range(K):
            trial = idx.repeat_interleave(J, 0).clone()
            trial[:, u] = torch.arange(J).repeat(B)
            g = run(model, rctx, c=vals[trial], identity=isid[trial])
            e = sq_error(g, rtruth).reshape(B, J)
            best = e.argmin(1)
            idx[:, u] = best
            err = e.gather(1, best[:, None])[:, 0]
    return idx.numpy(), err


def o_stage(model, ctx, truth, cands):
    """Greedy per stage, one c per realization shared by users."""
    B, J = len(truth), len(cands)
    vals = torch.tensor(np.nan_to_num(cands, nan=1.0), dtype=torch.float64)
    isid = torch.tensor(np.isnan(cands))
    rctx = ctx.repeat(J)
    rtruth = truth.repeat_interleave(J, 0)
    jj = torch.arange(J).repeat(B)
    g = ctx.g0
    chosen = np.empty((B, T), dtype=int)
    for t in range(T):
        gr = g.repeat_interleave(J, 0)
        out = stage(model, rctx, t, gr, c=vals[jj][:, None].expand(-1, K).contiguous(),
                    identity=isid[jj][:, None].expand(-1, K).contiguous())
        e = sq_error(out, rtruth).reshape(B, J)
        best = e.argmin(1)
        chosen[:, t] = best.numpy()
        g = out.reshape(B, J, *out.shape[1:])[torch.arange(B), best]
    return chosen, sq_error(g, truth)


def f_hard(model, ctx, truth):
    B = len(truth)
    ranks = torch.arange(1, 17)
    rctx = ctx.repeat(16)
    r = ranks.repeat(B)[:, None].expand(-1, K).contiguous()
    dummy = torch.ones(B * 16, K, dtype=torch.float64)
    g = run(model, rctx, c=dummy, shrink="hard", rank=r)
    return sq_error(g, truth.repeat_interleave(16, 0)).reshape(B, 16)


def o_grad(model, ctx, truth, start_rel, steps=300, lr=0.05):
    """Free log tau_{t,k} per realization, Adam on true NMSE, float64."""
    B = len(truth)
    en = energy(truth)
    logc = torch.log(start_rel.clone()).requires_grad_(True)       # (T, B, K)
    opt = torch.optim.Adam([logc], lr=lr)
    failed = torch.zeros(B, dtype=torch.bool)
    best = torch.full((B,), np.inf, dtype=torch.float64)
    best_logc = logc.detach().clone()
    min_gap = np.inf
    start_err = None
    for step in range(steps + 1):
        opt.zero_grad()
        g = ctx.g0
        gaps = []
        for t in range(T):
            g, info = stage(model, ctx, t, g, c=torch.exp(logc[t]), want=True)
            sv = info["sv"].detach()
            gaps.append(((sv[..., :-1] - sv[..., 1:]) / sv[..., :1].clamp_min(1e-300)).min(-1).values)
        nmse = sq_error(g, truth) / en
        gap = torch.stack(gaps).amin((0, 2))
        bad = ~torch.isfinite(nmse)
        fin = torch.where(bad, torch.zeros_like(nmse), nmse)
        with torch.no_grad():
            if step == 0:
                start_err = (fin * en).clone()
            min_gap = min(min_gap, float(gap[~failed].min()))
            improve = (fin < best) & ~bad & ~failed
            best = torch.where(improve, fin, best)
            best_logc[:, improve] = logc.detach()[:, improve]
        if step == steps:
            break
        fin.sum().backward()
        with torch.no_grad():
            gbad = ~torch.isfinite(logc.grad).all(0).all(-1)
            newly = (bad | gbad) & ~failed
            failed |= newly
            logc.grad[:, failed] = 0.0
        opt.step()
        with torch.no_grad():
            logc[:, failed] = torch.log(start_rel[:, failed])
    best = torch.where(failed, start_err / en, best)
    best_logc[:, failed] = torch.log(start_rel[:, failed])
    return dict(err=(best * en).detach(), c=torch.exp(best_logc).detach(), failed=failed,
                min_rel_gap=min_gap)


def references(obs, ref, snr):
    from core import REPO
    import sys
    sys.path.insert(0, str(REPO))
    from gdap_comparison.controls import fit_rician, select_rank, spectral_initial as np_init
    from tcom_runtime_bypass_20261017 import sparse_fast
    proto = json.loads((REPO / "output/matched_receiver_nmse/protocol.json").read_text())
    cfg = proto["sparse_settings_by_reference_and_snr"][f"{ref:g}/{snr:g}"][1]
    z, s, b, v = (x.numpy() for x in obs.args())
    start = np_init(z, s, b)
    rank, _ = select_rank(z, s, b, v, "hs1", selection_steps=25)
    hsgs, _ = fit_rician(z, s, b, v, start, rank, steps=100, sweeps=1)
    emgs, _ = fit_rician(z, s, b, v, start, np.full(len(z), 16), steps=100, sweeps=0)
    sparse = sparse_fast.estimate(obs, cfg).numpy()
    return dict(sparse=sparse, hsgs=hsgs, emgs=emgs)


def edge_fraction(idx_arrays, J):
    """Fraction of grid picks at the lower (index 0) or upper (index J-2) edge."""
    allidx = np.concatenate([np.ravel(a) for a in idx_arrays])
    return float(np.mean(allidx == 0)), float(np.mean(allidx == J - 2))


@torch.inference_mode(False)
def evaluate(job):
    ref, snr, time_only = job
    t_start = time.perf_counter()
    obs, truth = setting_data(ref, snr)
    ctx = context(obs)
    en = energy(truth)
    B = len(truth)
    grid = GRID.copy()
    extensions = []
    timing = {}
    while True:
        cands = grid_values(grid)
        J = len(cands)
        res = dict(per_fit=[])
        for k, model in enumerate(MODELS):
            if time_only and k > 0:
                break
            fit = {}
            with torch.no_grad():
                t0 = time.perf_counter()
                gL, rels, betas = run(model, ctx, trace=True)
                fit["L"] = sq_error(gL, truth).numpy()
                fit["L_c"] = rels.numpy()                       # (T, B, K)
                fit["L_beta"] = betas.numpy()
                timing["L"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                eg = per_real_errors(model, ctx, truth, cands).numpy()   # (B, J)
                timing["grid"] = time.perf_counter() - t0
                fit["grid_err"] = eg
                stats = np.array([fig2_stat(eg[:, j], en.numpy()) for j in range(J)])
                jfix = int(np.argmin(stats))
                fit["Ofix_idx"] = jfix
                fit["Ofix"] = eg[:, jfix]
                jreal = eg.argmin(1)
                fit["Oreal_idx"] = jreal
                fit["Oreal"] = eg[np.arange(B), jreal]
                if time_only:
                    t0 = time.perf_counter()
                    o_user(model, ctx.select(slice(0, 12)), truth[:12], cands, jreal[:12], passes=1)
                    timing["user_12x1pass"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    o_stage(model, ctx.select(slice(0, 12)), truth[:12], cands)
                    timing["stage_12"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    per_real_errors(model, ctx.select(slice(0, 12)), truth[:12], cands, shrink="p4")
                    timing["p4_12"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    f_hard(model, ctx.select(slice(0, 12)), truth[:12])
                    timing["hard_12"] = time.perf_counter() - t0
                    break
                t0 = time.perf_counter()
                uidx, uerr = o_user(model, ctx, truth, cands, jreal)
                fit["Ouser_idx"], fit["Ouser"] = uidx, uerr.numpy()
                timing["user"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                sidx, serr = o_stage(model, ctx, truth, cands)
                fit["Ostage_idx"], fit["Ostage"] = sidx, serr.numpy()
                timing["stage"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                ep4 = per_real_errors(model, ctx, truth, cands, shrink="p4").numpy()
                fit["p4_err"] = ep4
                fit["Fp4_idx"] = ep4.argmin(1)
                fit["Fp4"] = ep4.min(1)
                timing["p4"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                eh = f_hard(model, ctx, truth).numpy()
                fit["hard_err"] = eh
                fit["Fhard_rank"] = eh.argmin(1) + 1
                fit["Fhard"] = eh.min(1)
                timing["hard"] = time.perf_counter() - t0
            res["per_fit"].append(fit)
        if time_only:
            break
        idx_sets = []
        for fit in res["per_fit"]:
            idx_sets += [fit["Oreal_idx"], fit["Ouser_idx"], fit["Ostage_idx"], fit["Fp4_idx"]]
        idx_sets = [np.where(a == J - 1, -1, a) for a in idx_sets]     # identity is not an edge
        lo, hi = edge_fraction(idx_sets, J)
        step = np.log10(grid[1] / grid[0])
        n_dec = int(np.ceil(1 / step - 1e-9))       # same spacing, at least one decade
        if lo > EDGE_FRACTION and not any(e[0] == "low" for e in extensions):
            new = grid[0] * 10 ** (-step * np.arange(n_dec, 0, -1))
            extensions.append(("low", lo, float(new[0])))
            grid = np.r_[new, grid]
            continue
        if hi > EDGE_FRACTION and not any(e[0] == "high" for e in extensions):
            new = grid[-1] * 10 ** (step * np.arange(1, n_dec + 1))
            extensions.append(("high", hi, float(new[-1])))
            grid = np.r_[grid, new]
            continue
        res["edge_fraction_final"] = (lo, hi)
        break
    if time_only:
        return dict(ref=ref, snr=snr, timing=timing, J=J)

    # O-grad: receiver seed 0 only, SNR <= 5, 100 realizations.
    if snr in LOW_SNRS:
        t0 = time.perf_counter()
        sub = torch.tensor(GRAD_SUBSET)
        start_rel = torch.tensor(res["per_fit"][0]["L_c"])[:, sub]
        og = o_grad(MODELS[0], ctx.select(sub), truth[sub], start_rel)
        res["Ograd"] = og["err"].numpy()
        res["Ograd_c"] = og["c"].numpy()
        res["Ograd_failed"] = og["failed"].numpy()
        res["Ograd_min_rel_gap"] = og["min_rel_gap"]
        timing["grad"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    refs = references(obs, ref, snr)
    timing["references"] = time.perf_counter() - t0
    out = dict(ref=ref, snr=snr, grid=grid, extensions=json.dumps(extensions), energy=en.numpy(),
               edge_lo=res["edge_fraction_final"][0], edge_hi=res["edge_fraction_final"][1],
               timing=json.dumps(timing), runtime=time.perf_counter() - t_start)
    for name, g in refs.items():
        out[f"ref_{name}"] = (np.abs(g - truth.numpy()) ** 2).sum((-2, -1))
    keys = res["per_fit"][0].keys()
    for key in keys:
        out[f"fit_{key}"] = np.stack([np.asarray(f[key]) for f in res["per_fit"]])
    for key in ("Ograd", "Ograd_c", "Ograd_failed", "Ograd_min_rel_gap"):
        if key in res:
            out[key] = res[key]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{ref:g}_{snr:g}.npz", **out)
    return dict(ref=ref, snr=snr, runtime=out["runtime"], timing=timing, extensions=extensions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settings", nargs="*")
    a = ap.parse_args()
    jobs = [(r, s, a.time_only) for s in SNRS for r in REFS]
    if a.settings:
        want = set(a.settings)
        jobs = [j for j in jobs if f"{j[0]:g}/{j[1]:g}" in want]
    # Longest jobs (low SNR, with O-grad) first.
    jobs.sort(key=lambda j: j[1] not in LOW_SNRS)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker) as ex:
        for r in ex.map(evaluate, jobs):
            print(json.dumps(r, default=str), f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"TOTAL {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
