"""Phase 2: score the frozen schedule on fresh test cases.

Reads selected_c.json (checks its hash is recorded), runs the learned receiver,
the calibrated schedule and Sparse + EM on the same 30-pilot observations, and
afterwards evaluates every grid c on the test truth as a genie reference only.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
import torch

from common import (HERE, PROTOCOL, REPO, protocol, candidates, test_block, load_models, context,
                    run, sq_error, energy, grid_estimates, constant_c_estimate)


def init():
    global MODELS
    torch.set_num_threads(1)
    MODELS = load_models()


@torch.no_grad()
def job(args):
    ref, snr = args
    from tcom_runtime_bypass_20261017 import sparse_fast
    p = protocol()
    sel = json.loads((HERE / "selected_c.json").read_text())["selected"][f"{ref}/{snr:g}"]
    c_sel = np.nan if sel["identity"] else sel["c"]
    obs, truth = test_block(p, ref, snr)
    ctx = context(obs)
    learned, calibrated, genie = [], [], []
    passthrough = 0.0
    for model in MODELS:
        direct = model(*obs.args())
        _, rels, _ = run(model, ctx, trace=True)
        passthrough = max(passthrough, ((run(model, ctx, c=rels) - direct).abs().max()
                                        / direct.abs().max()).item())
        learned.append(sq_error(direct, truth).numpy())
        calibrated.append(sq_error(constant_c_estimate(model, ctx, c_sel), truth).numpy())
    t_sparse = time.perf_counter()
    cfg = p["sparse_em"]["settings"][f"{ref}/{snr:g}"][1]
    g_sparse = sparse_fast.estimate(obs, cfg)
    sparse = sq_error(torch.as_tensor(g_sparse), truth).numpy()
    t_sparse = time.perf_counter() - t_sparse
    # Genie reference, computed only after the calibrated arm is fixed above.
    cands = candidates(p)
    for model in MODELS:
        g = grid_estimates(model, ctx, cands)
        genie.append(sq_error(g, truth[:, None]).numpy())          # (B, J)
    return dict(ref=ref, snr=snr, learned=np.stack(learned), calibrated=np.stack(calibrated),
                sparse=sparse, genie_grid=np.stack(genie), energy=energy(truth).numpy(),
                passthrough=passthrough)


def main():
    p = protocol()
    frozen_path = HERE / "selected_c.json"
    frozen_hash = sha256(frozen_path.read_bytes()).hexdigest()
    assert json.loads(frozen_path.read_text())["protocol_sha256"] == sha256(PROTOCOL.read_bytes()).hexdigest()
    jobs = [(r, s) for r in p["reference_db"] for s in p["snr_db"]]
    t0 = time.perf_counter()
    res = []
    with ProcessPoolExecutor(4, initializer=init) as ex:
        for r in ex.map(job, jobs):
            res.append(r)
            print(f"tested {r['ref']}/{r['snr']:g}  passthrough {r['passthrough']:.1e}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    pt = max(r["passthrough"] for r in res)
    assert pt < 1e-12, pt
    np.savez_compressed(
        HERE / "test_errors.npz",
        settings=np.array([f"{r['ref']}/{r['snr']:g}" for r in res]),
        learned=np.stack([r["learned"] for r in res]),          # (S, fits, 144)
        calibrated=np.stack([r["calibrated"] for r in res]),    # (S, fits, 144)
        sparse=np.stack([r["sparse"] for r in res]),            # (S, 144)
        genie_grid=np.stack([r["genie_grid"] for r in res]),    # (S, fits, 144, J)
        energy=np.stack([r["energy"] for r in res]),            # (S, 144)
        candidates=candidates(p))
    (HERE / "test_run.json").write_text(json.dumps(dict(
        selected_c_sha256=frozen_hash, passthrough_max_rel=pt,
        runtime_s=time.perf_counter() - t0), indent=2) + "\n")
    print("done", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
