"""Phase 1: choose one shared c per setting from withheld-pilot Rician NLL only.

Writes calibration_scores.npz and selected_c.json (the frozen schedule).
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
import torch

from common import (HERE, PROTOCOL, PATHS, protocol, candidates, calibration_block, load_models,
                    context, run, grid_estimates, nll)


def init():
    global MODELS
    torch.set_num_threads(1)
    MODELS = load_models()


@torch.no_grad()
def job(args):
    ref, snr = args
    p = protocol()
    cands = candidates(p)
    fit, held = calibration_block(p, ref, snr)
    ctx = context(fit)
    zv, sv, bv, v = held.args()
    n = p["calibration_draws_per_path"]
    path_of = np.repeat(np.arange(len(PATHS)), n)
    scores = np.empty((len(MODELS), len(cands), len(PATHS)))
    passthrough = 0.0
    for k, model in enumerate(MODELS):
        direct = model(*fit.args())
        _, rels, _ = run(model, ctx, trace=True)
        g_pass = run(model, ctx, c=rels)
        passthrough = max(passthrough, ((g_pass - direct).abs().max() / direct.abs().max()).item())
        g = grid_estimates(model, ctx, cands)                       # (B, J, N, K)
        mu = torch.einsum("bjnk,bkp->bjnp", g, sv) + bv[:, None]
        case = nll(zv[:, None].expand_as(mu.real).reshape(-1, *zv.shape[1:]),
                   mu.reshape(-1, *mu.shape[2:]), v.repeat_interleave(len(cands))).mean((-2, -1))
        case = case.reshape(len(fit), len(cands)).numpy()
        assert np.isfinite(case).all()
        for gi in range(len(PATHS)):
            scores[k, :, gi] = case[path_of == gi].mean(0)
    # also the learned receiver's own withheld score, for reference
    learned = []
    for model in MODELS:
        g = model(*fit.args())
        mu = g @ sv + bv
        case = nll(zv, mu, v).mean((-2, -1)).numpy()
        learned.append([case[path_of == gi].mean() for gi in range(len(PATHS))])
    return ref, snr, scores, np.array(learned), passthrough


def main():
    p = protocol()
    proto_hash = sha256(PROTOCOL.read_bytes()).hexdigest()
    cands = candidates(p)
    jobs = [(r, s) for r in p["reference_db"] for s in p["snr_db"]]
    t0 = time.perf_counter()
    out = {}
    with ProcessPoolExecutor(4, initializer=init) as ex:
        for ref, snr, scores, learned, pt in ex.map(job, jobs):
            out[f"{ref}/{snr:g}"] = (scores, learned, pt)
            print(f"calibrated {ref}/{snr:g}  passthrough {pt:.1e}  {time.perf_counter() - t0:.0f}s", flush=True)
    keys = [f"{r}/{s:g}" for r, s in jobs]
    scores = np.stack([out[k][0] for k in keys])               # (settings, fits, J, paths)
    learned = np.stack([out[k][1] for k in keys])              # (settings, fits, paths)
    pt = max(out[k][2] for k in keys)
    assert pt < 1e-12, f"passthrough check failed: {pt}"
    mean_score = scores.mean(axis=(1, 3))                      # (settings, J)
    best = mean_score.argmin(1)
    selected = {}
    for i, k in enumerate(keys):
        j = int(best[i])
        selected[k] = dict(index=j, c=None if np.isnan(cands[j]) else float(cands[j]),
                           identity=bool(np.isnan(cands[j])),
                           at_grid_edge=bool(j in (0, len(cands) - 2)),
                           withheld_nll=float(mean_score[i, j]),
                           learned_withheld_nll=float(learned[i].mean()))
    np.savez_compressed(HERE / "calibration_scores.npz", scores=scores, learned=learned,
                        settings=np.array(keys), candidates=cands)
    frozen = dict(protocol_sha256=proto_hash, passthrough_max_rel=pt,
                  runtime_s=time.perf_counter() - t0, selected=selected)
    (HERE / "selected_c.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps({k: (v["c"], v["at_grid_edge"]) for k, v in selected.items()}, indent=1))
    print("selected_c.json sha256", sha256((HERE / "selected_c.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
