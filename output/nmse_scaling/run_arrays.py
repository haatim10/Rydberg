"""Extend the archived three-user channels to nested receiver arrays."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import sys

import numpy as np
import torch

from study import (DRAWS, ELEMENTS, FITS, METHODS, NOISE_SEED, OUT, PATH_REGIMES,
                   PILOTS, REFERENCES, SNRS, SPEC, SPEC_PATH, archived_block, file_hash)

ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from rydberg_sim.channel import steering_matrix
from rydberg_sim.monte_carlo import generate_channel_estimation_trial
from rydberg_sim.reference import generate_reference_field
from rydberg_sim.track_b_drivers import track_b_spec
from sahure.data import Observations
from sahure.math import spectral_initial as torch_start
from sahure.train import load_model
from tcom_incumbent_guard_20261019.risk_data import make_anchor
from tcom_followups_20261017.common import effective_trial_id
from tcom_runtime_bypass_20261017 import sparse_fast
from tcom_start_ablation_20261020.starts import adaptive_path

K = 3
BATCH = 16


def init_worker():
    global models
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = [load_model(adaptive_path(fit), dtype=torch.float64)[0].eval() for fit in FITS]
    assert all(model.config.structure == "adaptive" and model.config.core == "em" and
               model.config.stages == 10 and not model.config.final_only for model in models)


def extend_world(reference, path_count, regime_index, base):
    min_n, max_n = min(ELEMENTS), max(ELEMENTS)
    seed = SPEC["seed"] * 10000 + K * 100 + int(reference)
    full_channel = []
    full_reference = []
    for draw, path_counts in enumerate(base["paths"]):
        trial = effective_trial_id(draw, path_count)
        spec = track_b_spec(P=PILOTS, n_trials=trial + 1, N=min_n, K=K,
                            L=tuple(path_counts), master_seed=seed, experiment="sahure_expansion")
        world = generate_channel_estimation_trial(spec, trial, 10., reference)
        np.testing.assert_allclose(world.G, base["truth_g"][draw], atol=1e-13, rtol=1e-13)
        np.testing.assert_array_equal(world.S, base["pilots"][draw])
        np.testing.assert_array_equal(world.B, base["reference"][draw])
        full_channel.append(np.column_stack([
            steering_matrix(angles, max_n) @ gains for angles, gains in zip(world.theta, world.alpha)
        ]))
        full_reference.append(generate_reference_field(
            N=max_n, P=PILOTS, alpha_b=world.alpha_b, vartheta=spec.vartheta, c=spec.cfg.c,
        ).B)

    channel, ref_field = np.stack(full_channel), np.stack(full_reference)
    np.testing.assert_allclose(channel[:, :min_n], base["truth_g"], atol=1e-13, rtol=1e-13)
    np.testing.assert_array_equal(ref_field[:, :min_n], base["reference"])
    channel[:, :min_n] = base["truth_g"]
    rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, int(reference), regime_index]))
    components = rng.standard_normal((DRAWS, max_n - min_n, PILOTS, 2))
    extra_noise = (components[..., 0] + 1j * components[..., 1]) / np.sqrt(2)
    noise = np.concatenate((base["unit_noise"], extra_noise), axis=1)
    return channel, ref_field, noise


@torch.inference_mode()
def evaluate(reference, regime_index):
    regime, path_count = PATH_REGIMES[regime_index]
    saved_errors, saved_power = archived_block(K, reference, regime)
    seed = SPEC["seed"] * 10000 + K * 100 + int(reference)
    anchor = make_anchor(seed, range(DRAWS), path_count, reference, N=min(ELEMENTS), K=K,
                         snrs=SNRS, heldout_count=1, truth=True)
    base = dict(truth_g=anchor["g"], pilots=anchor["s"][..., :PILOTS],
                reference=anchor["b"][..., :PILOTS], unit_noise=anchor["unit_noise"][..., :PILOTS],
                paths=anchor["paths"])
    channel, ref_field, noise = extend_world(reference, path_count, regime_index, base)
    pilots = base["pilots"]
    errors = np.empty((len(ELEMENTS), len(SNRS), len(METHODS), DRAWS))
    power = np.empty((len(ELEMENTS), DRAWS))
    for n_index, n in enumerate(ELEMENTS):
        truth = channel[:, :n]
        reference_slice = ref_field[:, :n]
        mean_field = truth @ pilots + reference_slice
        power[n_index] = np.sum(np.abs(truth) ** 2, axis=(-2, -1))
        for s_index, snr in enumerate(SNRS):
            variance = np.full(DRAWS, K * 10 ** (-snr / 10))
            z = np.abs(mean_field + noise[:, :n] * np.sqrt(variance)[:, None, None])
            obs = Observations(*(torch.from_numpy(value) for value in (z, pilots, reference_slice, variance)))
            sample = obs.batch(slice(0, 2))
            np.testing.assert_allclose(torch_start(*sample.args()[:3]).numpy(),
                                       sparse_fast.spectral_initial(z[:2], pilots[:2], reference_slice[:2]),
                                       atol=1e-10, rtol=1e-9)
            config = SPEC["sparse_settings"][f"{reference:g}/{snr:g}"]
            assert config["dictionary_size"] >= n and config["factor"] > 0
            for start in range(0, DRAWS, BATCH):
                part = slice(start, start + BATCH)
                batch = obs.batch(part)
                estimates = [model(*batch.args()).numpy() for model in models]
                estimates.append(sparse_fast.estimate(batch, config).numpy())
                assert np.isfinite(estimates).all()
                errors[n_index, s_index, :, part] = np.sum(
                    np.abs(np.stack(estimates) - truth[part]) ** 2, axis=(-2, -1),
                )
    np.testing.assert_array_equal(power[0], saved_power)
    np.testing.assert_allclose(errors[0], saved_errors, atol=2e-9, rtol=1e-8)
    # Keep the anchored 32-element point identical in both figures after parity passes.
    errors[0] = saved_errors
    print(f"Completed {reference:g} dB reference, {regime} paths at all three array sizes", flush=True)
    return errors, power


def main():
    for fit in FITS:
        path = adaptive_path(fit)
        archive_key = f"tmp/Rydberg_gdap/{path.relative_to(ROOT).as_posix()}"
        assert file_hash(path) == SPEC["checkpoint_hashes"][archive_key]
    (OUT / "array_protocol.json").write_text(json.dumps({
        "elements": ELEMENTS, "users": K, "pilots": PILOTS, "snr_db": SNRS,
        "reference_db": REFERENCES, "path_regimes": PATH_REGIMES, "draws_per_path_regime": DRAWS,
        "base_protocol_sha256": file_hash(SPEC_PATH), "extension_noise_seed": NOISE_SEED,
        "design": "Extend the archived K=3 channels using the same path angles, gains, pilots, and first 32 "
                  "noise rows. Use independent noise for the added elements and nested subarrays. Recheck "
                  "inference against the archived 32-element scores before retaining the shared anchor point.",
        "learned": "Three original 30-context checkpoints, each evaluated separately, no retraining.",
        "sparse": "Same frozen SNR/reference settings at all array sizes.",
        "methods": METHODS,
    }, indent=2) + "\n")
    errors = np.empty((len(REFERENCES), len(PATH_REGIMES), len(ELEMENTS), len(SNRS), len(METHODS), DRAWS))
    power = np.empty((len(REFERENCES), len(PATH_REGIMES), len(ELEMENTS), DRAWS))
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker) as executor:
        jobs = {executor.submit(evaluate, reference, p): (r, p)
                for (r, reference), p in product(enumerate(REFERENCES), range(len(PATH_REGIMES)))}
        for job in as_completed(jobs):
            r, p = jobs[job]
            errors[r, p], power[r, p] = job.result()
    assert np.isfinite(errors).all() and (power > 0).all()
    np.savez_compressed(OUT / "array_nmse_data.npz", errors=errors, power=power,
                        elements=ELEMENTS, reference_db=REFERENCES, snr_db=SNRS, methods=METHODS)


if __name__ == "__main__":
    main()
