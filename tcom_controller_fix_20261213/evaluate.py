"""Single test run, after training and checkpoint selection of every arm.

Test bank: seed TEST['seed'] (new), 48 draws per path group (2, 4, U{3..7}),
11 SNRs x 3 references. Every arm sees the same 30-pilot observations; channel
truth is used only to compute squared error and energy.

Arms: L0 (existing three fits), each trained arm present (best.pt of each seed),
T (L0 with the frozen pilot-calibrated c, main SNRs only), Sparse + EM, one-sweep
HS-GS, EM-GS.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sahure.data import Observations  # noqa: E402
from sahure.train import load_model  # noqa: E402
from tcom_incumbent_guard_20261019.risk_data import make_anchor, observed  # noqa: E402
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path  # noqa: E402
from tcom_controller_fix_20261213.protocol import ROOT, REPORT, TEST, ARM_ORDER, write_json, now  # noqa: E402
from tcom_controller_fix_20261213.model import FixedHankelEstimator, FixConfig, load_original_into_copy  # noqa: E402

SEL_C = REPO / "reports/pilot_calibrated_tau/selected_c.json"
SPARSE_PROTO = REPO / "output/matched_receiver_nmse/protocol.json"
OUT = Path(ROOT) / "test"


def trained_arms():
    arms = {}
    for arm in ARM_ORDER:
        paths = [Path(ROOT) / "checkpoints" / arm / f"seed_{s}" for s in SEEDS]
        if all((p / "status.json").exists() for p in paths):
            arms[arm] = [p / "best.pt" for p in paths]
    return arms


def load_fix(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = FixedHankelEstimator(FixConfig(**st["model_config"])).to(torch.float64)
    m.load_state_dict(st["model"])
    return m.eval(), st["best_epoch"]


def init():
    global MODELS
    torch.set_num_threads(1)
    MODELS = {"L0": [load_original_into_copy(load_model(adaptive_path(s), dtype=torch.float64)[0].state_dict())
                     for s in SEEDS]}
    for arm, paths in trained_arms().items():
        MODELS[arm] = [load_fix(p)[0] for p in paths]


def block(ref, snr):
    banks = [make_anchor(TEST["seed"], range(TEST["draws_per_path"]), L, ref, snrs=(snr,),
                         heldout_count=1, truth=True) for L in TEST["path_groups"]]
    blocks = [observed(bank, snr, P=30) for bank in banks]
    obs = Observations(*(torch.cat(v) for v in zip(*(b.args() for b in blocks))))
    truth = torch.tensor(np.concatenate([bank["g"] for bank in banks]), dtype=torch.complex128)
    return obs, truth


def err(g, truth):
    return (torch.as_tensor(g).detach() - truth).abs().square().sum((-2, -1)).numpy()


@torch.no_grad()
def job(args):
    ref, snr = args
    from gdap_comparison.controls import fit_rician, select_rank, spectral_initial as np_init
    from tcom_runtime_bypass_20261017 import sparse_fast
    obs, truth = block(ref, snr)
    args_ = obs.args()
    key = f"{ref:g}/{snr:g}"
    out = dict(ref=ref, snr=snr, energy=(truth.abs().square().sum((-2, -1))).numpy())
    # observation fingerprint: every arm below uses exactly these tensors
    out["obs_sha"] = sha256(b"".join(x.numpy().tobytes() for x in args_)).hexdigest()
    for arm, models in MODELS.items():
        e, c_med, c_stage = [], [], []
        for m in models:
            g, rels, _ = m(*args_, trace=True)
            e.append(err(g, truth))
            c_med.append(rels.median(0).values.median(-1).values.numpy())   # per case
            c_stage.append(rels.median(-1).values.numpy())                  # (stages, B)
        out[arm] = np.stack(e)
        out[arm + ":c"] = np.stack(c_med)
        out[arm + ":c_stage"] = np.stack(c_stage)
    sel = json.loads(SEL_C.read_text())["selected"].get(key)
    if sel is not None:
        assert not sel["identity"]
        B, K = args_[0].shape[0], args_[1].shape[1]
        cfix = torch.full((B, K), float(sel["c"]), dtype=torch.float64)
        out["T"] = np.stack([err(m(*args_, c_override=cfix), truth) for m in MODELS["L0"]])
    cfg = json.loads(SPARSE_PROTO.read_text())["sparse_settings_by_reference_and_snr"][key][1]
    out["SparseEM"] = err(sparse_fast.estimate(obs, cfg), truth)
    z, s, b, v = (x.numpy() for x in args_)
    start = np_init(z, s, b)
    rank, _ = select_rank(z, s, b, v, "hs1", selection_steps=25)
    out["HSGS"] = err(fit_rician(z, s, b, v, start, rank, steps=100, sweeps=1)[0], truth)
    out["EMGS"] = err(fit_rician(z, s, b, v, start, np.full(len(z), 16), steps=100, sweeps=0)[0], truth)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arms = trained_arms()
    assert "L3" in arms, "L3 must be finished before the test run"
    selection = {arm: [dict(seed=s, best_epoch=load_fix(p)[1]) for s, p in zip(SEEDS, paths)]
                 for arm, paths in arms.items()}
    jobs = [(r, s) for r in TEST["refs"] for s in TEST["snrs_figure"]]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(4, initializer=init) as ex:
        for r in ex.map(job, jobs):
            res.append(r)
            print(f"tested {r['ref']}/{r['snr']:g} {time.time() - t0:.0f}s", flush=True)
    save = {}
    for r in res:
        k = f"{r['ref']:g}/{r['snr']:g}"
        for name, val in r.items():
            if isinstance(val, np.ndarray):
                save[f"{k}|{name}"] = val
    np.savez_compressed(OUT / "test_errors.npz", **save)
    write_json(OUT / "test_run.json", dict(
        at=now(), test_seed=TEST["seed"], arms=["L0"] + list(arms) + ["T", "SparseEM", "HSGS", "EMGS"],
        selection=selection, selected_c_sha256=sha256(SEL_C.read_bytes()).hexdigest(),
        obs_sha={f"{r['ref']:g}/{r['snr']:g}": r["obs_sha"] for r in res},
        seconds=time.time() - t0))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
