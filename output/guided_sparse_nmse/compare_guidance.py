"""Add learned Hankel guidance to the original sparse M-step on matched cases."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
CASCADE = OUT.parent / "sparse_learned_cascade"
sys.path.insert(0, str(CASCADE))
import compare as matched
from compare import BASE, PATHS, SEEDS, STAGES, WARM_MAX_SNR, receiver
from tcom_runtime_bypass_20261017 import sparse_fast

ETA_FRACTION = 0.05


def proposal(model, obs, channel, stage):
    """Call just stage t of the frozen forward pass, retaining the original stage feature."""
    def stage_range(number_of_stages):
        assert number_of_stages == STAGES
        return (stage,)

    with patch.object(receiver, "range", stage_range, create=True):
        with patch.object(receiver, "spectral_initial", return_value=channel):
            return model(*obs.args())


def verify_proposal(model, obs, channel):
    expected = matched.learned_with_start(model, obs, channel)
    for stage, expected_output in enumerate(expected):
        actual = proposal(model, obs, channel, stage)
        torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)
        channel = actual


def squared_error(channel, truth):
    return (np.abs(channel - truth) ** 2).sum(axis=(-1, -2))


@torch.inference_mode()
def evaluate(reference, snr, seed, draws, config, verify):
    obs, truth = matched.paired_inputs(reference, snr, seed, draws)
    z, s, b, v = sparse_fast.as_numpy(obs)
    _, elements, pilots = z.shape
    dictionary_size = config["dictionary_size"]
    inner = config["inner_steps"]
    total_rounds = config["iterations"]
    assert total_rounds >= STAGES and config["factor"] > 0
    initial = sparse_fast.spectral_initial(z, s, b)
    frame = sparse_fast.AngleFrame(elements, dictionary_size)
    coefficients = (elements / dictionary_size) * frame.adjoint(initial)
    lam = config["factor"] * np.sqrt(v * pilots * np.log(dictionary_size))
    sh = s.conj().swapaxes(-1, -2)
    gram = s @ sh
    max_eigenvalue = np.linalg.eigvalsh(gram)[:, -1, None, None]
    eta = ETA_FRACTION * pilots
    guided_gram = gram + eta * np.eye(s.shape[1], dtype=s.dtype)
    original_step = 1 / ((dictionary_size / elements) * max_eigenvalue)
    guided_step = 1 / ((dictionary_size / elements) * (max_eigenvalue + eta))

    def sparse_round(state, target_channel=None):
        x, g = state
        target = sparse_fast.posterior_field(z, g @ s + b, v) - b
        rhs = target @ sh
        constant = 0.5 * np.sum(np.abs(target) ** 2, axis=(-2, -1)) if inner > 2 else None
        if target_channel is None:
            normal, step = gram, original_step
        else:
            normal, step = guided_gram, guided_step
            rhs = rhs + eta * target_channel
            if constant is not None:
                constant = constant + 0.5 * eta * np.sum(np.abs(target_channel) ** 2, axis=(-2, -1))
        return sparse_fast._mstep(x, g, frame, normal, rhs, lam, step, inner, constant=constant)[:2]

    prefix = (coefficients, initial)
    for _ in range(total_rounds - STAGES):
        prefix = sparse_round(prefix)

    zero = prefix
    for _ in range(STAGES):
        zero = sparse_round(zero)
    learned = [model(*obs.args()).numpy() for model in matched.models]
    if verify:
        sample = obs.batch(slice(0, 2))
        verify_proposal(matched.models[0], sample, torch.from_numpy(prefix[1][:2]))
        zero_reference = sparse_fast.estimate(sample, config).numpy()
        np.testing.assert_allclose(zero[1][:2], zero_reference, rtol=1e-10, atol=1e-12)

    guided = learned
    if snr <= WARM_MAX_SNR:
        guided = []
        for model in matched.models:
            state = prefix
            for stage in range(STAGES):
                target_channel = proposal(model, obs, torch.from_numpy(state[1]), stage)
                state = sparse_round(state, target_channel.numpy())
            guided.append(state[1])

    error = lambda channels: np.stack([squared_error(g, truth) for g in channels]).reshape(
        len(channels), len(PATHS), draws,
    )
    power = (np.abs(truth) ** 2).sum(axis=(-1, -2)).reshape(len(PATHS), draws)
    results = error([zero[1]]), error(learned), error(guided), power
    assert all(np.isfinite(array).all() for array in results) and (power > 0).all()
    return results


def main():
    base_path = BASE / "protocol.json"
    spec = json.loads(base_path.read_text())
    checkpoint_protocol = json.loads((OUT.parent / "learned_filter_variants" / "protocol.json").read_text())
    for fit in SEEDS:
        assert matched.digest(matched.adaptive_path(fit)) == checkpoint_protocol["checkpoints_sha256"][str(fit)]
    refs, snrs = spec["reference_db"], spec["snr_db"]
    seed, draws = spec["test_seed"], spec["draws_per_path_setting"]
    assert (spec["array_elements"], spec["users"], spec["input_pilots"]) == (32, 3, 30)
    grid = (len(refs), len(snrs))
    sparse = np.empty((*grid, 1, len(PATHS), draws))
    learned = np.empty((*grid, len(SEEDS), len(PATHS), draws))
    guided = np.empty_like(learned)
    power = np.empty((*grid, len(PATHS), draws))
    (OUT / "protocol.json").write_text(json.dumps({
        "base_protocol_sha256": matched.digest(base_path), "test_seed": seed, "draws_per_path": draws,
        "references_db": refs, "snr_grid_db": snrs, "eta": ETA_FRACTION * spec["input_pilots"],
        "weight_rule": "eta = 0.05 * pilot count, fixed before this experiment.",
        "last_sparse_rounds_with_guidance": STAGES, "guidance_max_snr_db": WARM_MAX_SNR,
        "other_sparse_settings": "Original configuration at each cell. The unguided prefix and guided "
                                 "suffix together use the original total outer rounds and inner update count.",
        "learned": "All three original frozen fits evaluated independently. At each guided round the same "
                   "numbered learned stage is used to propose a channel from the current sparse estimate.",
        "higher_snr": "Above 5 dB the hybrid returns the original learned receiver.",
        "scope": "Exploratory fixed-weight comparison on the same previously used benchmark cases.",
    }, indent=2) + "\n")

    with ProcessPoolExecutor(max_workers=4, initializer=matched.init_worker) as executor:
        jobs = {}
        for (r, ref), (s, snr) in product(enumerate(refs), enumerate(snrs)):
            config = spec["sparse_settings_by_reference_and_snr"][f"{ref:g}/{snr:g}"][1]
            jobs[executor.submit(evaluate, ref, snr, seed, draws, config, r == s == 0)] = (r, s)
        counts = [0] * len(refs)
        for job in as_completed(jobs):
            r, s = jobs[job]
            sparse[r, s], learned[r, s], guided[r, s], power[r, s] = job.result()
            counts[r] += 1
            if counts[r] == len(snrs):
                print(f"Completed the {refs[r]:g} dB reference sweep", flush=True)

    with np.load(CASCADE / "nmse_data.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["reference_db"], refs)
        np.testing.assert_array_equal(data["snr_db"], snrs)
        np.testing.assert_array_equal(data["fits"], SEEDS)
        np.testing.assert_array_equal(power, np.broadcast_to(data["channel_power"][:, None], power.shape))
        np.testing.assert_allclose(learned, data["learned"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(sparse[:, :, 0], data["sparse"][:, :, 1], rtol=1e-10, atol=1e-12)
    upper = np.asarray(snrs) > WARM_MAX_SNR
    np.testing.assert_array_equal(guided[:, upper], learned[:, upper])
    assert np.any(guided[:, ~upper] != sparse[:, ~upper])
    np.savez_compressed(OUT / "nmse_data.npz", sparse=sparse, learned=learned, guided=guided,
                        channel_power=power[:, 0], reference_db=refs, snr_db=snrs, fits=SEEDS,
                        eta=ETA_FRACTION * spec["input_pilots"], cutoff=WARM_MAX_SNR)
    print("Verified eta=0 against standalone Sparse + EM and the higher-SNR branch against learned.", flush=True)


if __name__ == "__main__":
    main()
