"""Compare the frozen learned receiver, one-sweep HS-GS, and Sparse + EM."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / "learned_filter_variants"
REPO = OUT.parents[1]
sys.path.insert(0, str(REPO))
from gdap_comparison.controls import fit_rician, select_rank, spectral_initial
from sahure.data import Observations
from sahure.math import spectral_initial as torch_spectral_initial
from sahure.train import load_model
from tcom_incumbent_guard_20261019.risk_data import make_anchor, observed
from tcom_runtime_bypass_20261017 import sparse_fast
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path

POLICY = REPO / "results/tcom_filter_continuation_20261019/policy.json"
PATHS = (2, 4, None)
SELECTION_STEPS = 25
REFIT_STEPS = 100
METHODS = ("Learned receiver", "One-sweep HS-GS", "Sparse + EM")


def init_worker():
    global models
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = [load_model(adaptive_path(seed), dtype=torch.float64)[0].eval() for seed in SEEDS]


def sparse_setting(policy, ref, snr):
    choices = policy[f"{ref:g}"]
    key = min(choices, key=lambda value: (abs(float(value) - snr), float(value)))
    return key, choices[key]["config"]


@torch.inference_mode()
def evaluate(job):
    ref, snr, seed, draws, sparse_config = job
    banks = [make_anchor(seed, range(draws), paths, ref, snrs=(snr,),
                         heldout_count=1, truth=True) for paths in PATHS]
    observations = [observed(bank, snr, P=30) for bank in banks]
    obs = Observations(*(torch.cat(values) for values in zip(*(item.args() for item in observations))))
    z, s, b, variance = (x.numpy() for x in obs.args())
    truth = np.concatenate([bank["g"] for bank in banks])
    assert z.shape == (len(PATHS) * draws, 32, 30) and s.shape == (len(z), 3, 30)
    np.testing.assert_allclose(variance, 3 * 10 ** (-snr / 10), rtol=1e-13)

    start = spectral_initial(z, s, b)
    sample = obs.batch(slice(0, 2))
    np.testing.assert_allclose(start[:2], torch_spectral_initial(*sample.args()[:3]).numpy(),
                               rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(start[:2], sparse_fast.spectral_initial(z[:2], s[:2], b[:2]),
                               rtol=1e-9, atol=1e-11)
    rank, _ = select_rank(z, s, b, variance, "hs1", selection_steps=SELECTION_STEPS)
    hsgs, _ = fit_rician(z, s, b, variance, start, rank, steps=REFIT_STEPS, sweeps=1)
    sparse = sparse_fast.estimate(obs, sparse_config).numpy()
    learned = [model(*obs.args()).numpy() for model in models]
    errors = np.stack([(np.abs(g - truth) ** 2).sum(axis=(-1, -2))
                       for g in (*learned, hsgs, sparse)])
    energy = (np.abs(truth) ** 2).sum(axis=(-1, -2))
    assert np.isfinite(errors).all() and (energy > 0).all()
    return errors.reshape(len(SEEDS) + 2, len(PATHS), draws), energy.reshape(len(PATHS), draws)


def main():
    parent = json.loads((PARENT / "protocol.json").read_text())
    refs, snrs = parent["reference_db"], parent["snr_db"]
    seed, draws = parent["test_seed"], parent["test_draws_per_path"]
    assert (parent["array_elements"], parent["users"], parent["input_pilots"]) == (32, 3, 30)
    for fit in SEEDS:
        assert sha256(adaptive_path(fit).read_bytes()).hexdigest() == parent["checkpoints_sha256"][str(fit)]
    sparse_policy = json.loads(POLICY.read_text())["compact_choices"]
    settings = {f"{ref:g}/{snr:g}": sparse_setting(sparse_policy, ref, snr)
                for ref, snr in product(refs, snrs)}
    jobs = [(ref, snr, seed, draws, settings[f"{ref:g}/{snr:g}"][1])
            for ref, snr in product(refs, snrs)]
    (OUT / "protocol.json").write_text(json.dumps({
        "input_bank": "Exact regeneration of the five-filter comparison test cases",
        "bank_protocol_sha256": sha256((PARENT / "protocol.json").read_bytes()).hexdigest(),
        "array_elements": 32, "users": 3, "input_pilots": 30, "test_seed": seed,
        "reference_db": refs, "snr_db": snrs, "path_settings": parent["path_settings"],
        "draws_per_path_setting": draws, "learned_fits": SEEDS,
        "hs_gs": "One Hankel sweep per EM update. Compare ranks 1–16 using 25 updates on 21 pilots and "
                 "Rician loss on 9 withheld pilots. Refit with 100 EM updates on all 30 pilots.",
        "sparse_em": "Reuse the frozen policy from the receiver benchmark. Use the nearest SNR bin, "
                     "with ties sent to the lower bin. This clamps negative SNRs to the 0 dB configuration.",
        "sparse_policy_sha256": sha256(POLICY.read_bytes()).hexdigest(),
        "sparse_settings_by_reference_and_snr": settings,
        "nmse": parent["nmse"],
    }, indent=2, allow_nan=False) + "\n")

    results = []
    with ProcessPoolExecutor(max_workers=5, initializer=init_worker) as executor:
        for index, result in enumerate(executor.map(evaluate, jobs), start=1):
            results.append(result)
            if index % len(snrs) == 0:
                print(f"Finished reference {jobs[index - 1][0]} dB", flush=True)
    errors = np.stack([result[0] for result in results]).reshape(
        len(refs), len(snrs), len(SEEDS) + 2, len(PATHS), draws
    )
    energy = np.stack([result[1] for result in results]).reshape(
        len(refs), len(snrs), len(PATHS), draws
    )
    with np.load(PARENT / "nmse_data.npz", allow_pickle=False) as previous:
        adaptive = list(previous["variants"]).index("adaptive_both")
        np.testing.assert_array_equal(previous["fits"], SEEDS)
        np.testing.assert_array_equal(previous["reference_db"], refs)
        np.testing.assert_array_equal(previous["snr_db"], snrs)
        np.testing.assert_array_equal(energy, np.broadcast_to(previous["channel_power"][:, None], energy.shape))
        reference_errors = previous["squared_error"][..., adaptive, :].transpose(0, 1, 3, 2, 4)
        np.testing.assert_allclose(errors[:, :, :len(SEEDS)], reference_errors, rtol=1e-10, atol=1e-12)
    np.savez_compressed(OUT / "nmse_data.npz", squared_error=errors, channel_power=energy[:, 0],
                        reference_db=refs, snr_db=snrs, fits=SEEDS, methods=METHODS)


if __name__ == "__main__":
    main()
