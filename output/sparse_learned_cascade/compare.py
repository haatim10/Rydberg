"""Evaluate a sparse EM warm start in the unchanged learned receiver."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "matched_receiver_nmse"
REPO = OUT.parents[1]
sys.path.insert(0, str(REPO))
from sahure import model as receiver
from sahure.data import Observations
from sahure.train import load_model
from tcom_incumbent_guard_20261019.risk_data import make_anchor, observed
from tcom_runtime_bypass_20261017.sparse_fast import trajectory
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path

PATHS = (2, 4, None)
WARM_ROUNDS = 8
WARM_MAX_SNR = 5.0
STAGES = 10


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def init_worker():
    global models
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = [load_model(adaptive_path(seed), dtype=torch.float64)[0].eval() for seed in SEEDS]
    assert all(model.config.core == "em" and model.config.structure == "adaptive" and
               model.config.stages == STAGES and not model.config.final_only for model in models)


def sparse_start_and_final(obs, config):
    full_rounds = config["iterations"]
    assert 0 < WARM_ROUNDS < full_rounds and config["factor"] > 0
    snapshots, _ = trajectory(obs, config["factor"], d=config["dictionary_size"],
                              inner=config["inner_steps"], budgets=(WARM_ROUNDS, full_rounds))
    return snapshots[WARM_ROUNDS], snapshots[full_rounds]


def learned_with_start(model, obs, start):
    def supplied_start(z, s, b):
        assert start.shape == (z.shape[0], z.shape[1], s.shape[1])
        return start

    with patch.object(receiver, "spectral_initial", side_effect=supplied_start) as initializer:
        final, trace = model(*obs.args(), diagnostics=True)
    assert initializer.call_count == 1 and len(trace) == STAGES
    assert torch.equal(final, trace[-1]["g"])
    return [step["g"] for step in trace]


def squared_error(g, truth):
    return (np.abs(g.numpy() - truth) ** 2).sum(axis=(-2, -1))


def paired_inputs(ref, snr, seed, draws):
    banks = [make_anchor(seed, range(draws), paths, ref, snrs=(snr,),
                         heldout_count=1, truth=True) for paths in PATHS]
    observations = [observed(bank, snr, P=30) for bank in banks]
    obs = Observations(*(torch.cat(items) for items in zip(*(item.args() for item in observations))))
    truth = np.concatenate([bank["g"] for bank in banks])
    assert obs.z.shape == (len(PATHS) * draws, 32, 30) and obs.s.shape == (len(truth), 3, 30)
    np.testing.assert_allclose(obs.sigma2.numpy(), 3 * 10 ** (-snr / 10), rtol=1e-13)
    return obs, truth


@torch.inference_mode()
def evaluate(ref, snr, seed, draws, config, verify):
    obs, truth = paired_inputs(ref, snr, seed, draws)
    short, sparse = sparse_start_and_final(obs, config)

    if verify:
        sample = obs.batch(slice(0, 2))
        reference_start = receiver.spectral_initial(*sample.args()[:3])
        spectral = models[0](*sample.args())
        spectral_trace = learned_with_start(models[0], sample, reference_start)
        torch.testing.assert_close(spectral, spectral_trace[-1], rtol=0, atol=0)
        standalone, _ = trajectory(sample, config["factor"], d=config["dictionary_size"],
                                   inner=config["inner_steps"], budgets=(WARM_ROUNDS,))
        torch.testing.assert_close(short[:2], standalone[WARM_ROUNDS], rtol=1e-10, atol=1e-12)

    learned_errors, warm_errors = [], []
    for model in models:
        learned = model(*obs.args())
        warm_trace = learned_with_start(model, obs, short)
        learned_errors.append(squared_error(learned, truth))
        warm_errors.append([squared_error(stage, truth) for stage in warm_trace])
    learned_errors = np.stack(learned_errors).reshape(len(SEEDS), len(PATHS), draws)
    warm_errors = np.stack(warm_errors).reshape(len(SEEDS), STAGES, len(PATHS), draws)
    sparse_errors = np.stack([squared_error(value, truth) for value in (short, sparse)]).reshape(
        2, len(PATHS), draws,
    )
    energy = (np.abs(truth) ** 2).sum(axis=(-1, -2)).reshape(len(PATHS), draws)
    assert all(np.isfinite(values).all() for values in (learned_errors, warm_errors, sparse_errors))
    assert (energy > 0).all()
    return learned_errors, sparse_errors, warm_errors, energy


def main():
    matched_path = BASE / "protocol.json"
    matched = json.loads(matched_path.read_text())
    checkpoint_protocol = json.loads((OUT.parent / "learned_filter_variants" / "protocol.json").read_text())
    refs, snrs = matched["reference_db"], matched["snr_db"]
    seed, draws = matched["test_seed"], matched["draws_per_path_setting"]
    assert (matched["array_elements"], matched["users"], matched["input_pilots"]) == (32, 3, 30)
    assert tuple(matched["learned_fits"]) == SEEDS
    for fit in SEEDS:
        assert digest(adaptive_path(fit)) == checkpoint_protocol["checkpoints_sha256"][str(fit)]
    grid = (len(refs), len(snrs))
    learned = np.empty((*grid, len(SEEDS), len(PATHS), draws))
    sparse = np.empty((*grid, 2, len(PATHS), draws))
    cascade = np.empty((*grid, len(SEEDS), STAGES, len(PATHS), draws))
    power = np.empty((*grid, len(PATHS), draws))

    (OUT / "protocol.json").write_text(json.dumps({
        "base_protocol_sha256": digest(matched_path), "test_seed": seed, "draws_per_path": draws,
        "reference_db": refs, "snr_db": snrs, "fits": SEEDS, "warm_sparse_rounds": WARM_ROUNDS,
        "learned_stages": STAGES, "freeze_learned_weights": True,
        "design": "Replace only the spectral initializer of the learned receiver with round eight of the "
                  "existing Sparse + EM solver. Keep the same observations, remaining sparse settings, and "
                  "all ten learned stages. Recompute and check both standalone baselines.",
        "use_warm_start_up_to_snr_db": WARM_MAX_SNR,
        "scope": "Exploratory re-use of the matched test bank. The cutoff is fixed from the earlier comparison. "
                 "Compute the always-warm cascade as a separate diagnostic.",
    }, indent=2) + "\n")

    with ProcessPoolExecutor(max_workers=4, initializer=init_worker) as executor:
        jobs = {}
        for (r, ref), (s, snr) in product(enumerate(refs), enumerate(snrs)):
            config = matched["sparse_settings_by_reference_and_snr"][f"{ref:g}/{snr:g}"][1]
            jobs[executor.submit(evaluate, ref, snr, seed, draws, config, r == s == 0)] = (r, s)
        counts = [0] * len(refs)
        for job in as_completed(jobs):
            r, s = jobs[job]
            learned[r, s], sparse[r, s], cascade[r, s], power[r, s] = job.result()
            counts[r] += 1
            if counts[r] == len(snrs):
                print(f"Completed the {refs[r]:g} dB reference sweep", flush=True)

    with np.load(BASE / "nmse_data.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(previous["reference_db"], refs)
        np.testing.assert_array_equal(previous["snr_db"], snrs)
        np.testing.assert_array_equal(previous["fits"], SEEDS)
        np.testing.assert_array_equal(power, np.broadcast_to(previous["channel_power"][:, None], power.shape))
        np.testing.assert_allclose(learned, previous["squared_error"][:, :, :len(SEEDS)], rtol=1e-10, atol=1e-12)
        sparse_index = len(SEEDS) + list(previous["methods"]).index("Sparse + EM") - 1
        np.testing.assert_allclose(sparse[:, :, -1], previous["squared_error"][:, :, sparse_index],
                                   rtol=1e-10, atol=1e-12)

    mask = (np.asarray(snrs) <= WARM_MAX_SNR)[None, :, None, None, None]
    hybrid = np.where(mask, cascade[:, :, :, -1], learned)
    np.testing.assert_array_equal(hybrid[:, np.asarray(snrs) > WARM_MAX_SNR],
                                  learned[:, np.asarray(snrs) > WARM_MAX_SNR])
    np.savez_compressed(OUT / "nmse_data.npz", learned=learned, sparse=sparse, cascade=cascade,
                        hybrid=hybrid, channel_power=power[:, 0], fits=SEEDS,
                        reference_db=refs, snr_db=snrs, warm_max_snr=WARM_MAX_SNR)
    print("Verified both standalone baselines and exact high-SNR parity for the switched cascade.", flush=True)


if __name__ == "__main__":
    main()
