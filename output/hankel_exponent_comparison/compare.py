"""Swap only the Hankel shrinkage exponent in the frozen learned receiver."""

from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "learned_filter_variants"
sys.path.insert(0, str(BASE))
from run import (PATHS, REFERENCES, SEEDS, SNRS, TEST_DRAWS, TEST_SEED,
                 adaptive_path, load_model, make_banks, receiver, shared_block)
import numpy as np
import torch


def spectral_shrink(h, relative_tau, *, exponent):
    q = min(h.shape[-2:])
    scale = (h.abs().square().sum((-2, -1)) / q).clamp_min(1e-24).sqrt()
    u, singular, vh = torch.linalg.svd(h / scale[..., None, None], full_matrices=False)
    singular_power = singular.pow(exponent)
    gain = singular_power / (singular_power + relative_tau[..., None].pow(exponent))
    shrunk = (u * (singular * gain).unsqueeze(-2)) @ vh
    return shrunk * scale[..., None, None], relative_tau * scale


def verify_swap(model, sample):
    original = receiver.smooth_shrink
    first_inputs = {}

    def record(key, shrink):
        def filter_call(h, tau):
            if key not in first_inputs:
                first_inputs[key] = (h.clone(), tau.clone())
            return shrink(h, tau)
        return filter_call

    for exponent, shrink in ((2, original), (4, partial(spectral_shrink, exponent=4))):
        with patch.object(receiver, "smooth_shrink", side_effect=record(exponent, shrink)) as mock:
            _, trace = model(*sample.args(), diagnostics=True)
        assert mock.call_count == model.config.stages
        first_inputs[exponent] += (trace[0]["beta"], torch.stack([step["gamma"] for step in trace]))
    for left, right in zip(first_inputs[2], first_inputs[4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    h, tau = first_inputs[2][:2]
    original_h, original_tau = original(h, tau)
    spectral_h, spectral_tau = spectral_shrink(h, tau, exponent=2)
    torch.testing.assert_close(spectral_h, original_h, rtol=2e-10, atol=2e-12)
    torch.testing.assert_close(spectral_tau, original_tau, rtol=0, atol=0)
    h4, _ = spectral_shrink(h, tau, exponent=4)
    singular = torch.linalg.svdvals(h)
    fourth = singular.pow(4)
    expected = singular * fourth / (fourth + original_tau[..., None].pow(4))
    torch.testing.assert_close(torch.linalg.svdvals(h4), expected, rtol=1e-10, atol=1e-12)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = json.loads((BASE / "protocol.json").read_text())
    assert protocol["test_seed"] == TEST_SEED and protocol["test_draws_per_path"] == TEST_DRAWS
    assert protocol["input_pilots"] == 30 and tuple(protocol["snr_db"]) == SNRS
    assert tuple(protocol["reference_db"]) == REFERENCES
    models = []
    for seed in SEEDS:
        checkpoint = adaptive_path(seed)
        assert sha256(checkpoint.read_bytes()).hexdigest() == protocol["checkpoints_sha256"][str(seed)]
        model, _ = load_model(checkpoint, dtype=torch.float64)
        assert model.config.core == "em" and model.config.stages == 10
        assert model.config.structure == "adaptive" and not model.config.final_only
        models.append(model)

    with np.load(BASE / "nmse_data.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["fits"], SEEDS)
        np.testing.assert_array_equal(data["reference_db"], REFERENCES)
        np.testing.assert_array_equal(data["snr_db"], SNRS)
        archived_errors = data["squared_error"][..., list(data["variants"]).index("adaptive_both"), :]
        archived_power = data["channel_power"]
        path_settings = data["path_settings"]

    errors = np.empty((*archived_errors.shape[:-1], 2, TEST_DRAWS))
    power = np.empty_like(archived_power)
    banks = make_banks(TEST_SEED, TEST_DRAWS, SNRS, holdout=1, truth=True)
    shrink4 = partial(spectral_shrink, exponent=4)
    for i, ref in enumerate(REFERENCES):
        truth = np.concatenate([banks[ref, paths]["g"] for paths in PATHS])
        power[i] = (np.abs(truth) ** 2).sum(axis=(-2, -1)).reshape(len(PATHS), TEST_DRAWS)
        for j, snr in enumerate(SNRS):
            obs = shared_block(banks, ref, snr, 30)
            for k, model in enumerate(models):
                if i == j == k == 0:
                    verify_swap(model, obs.batch(slice(0, 2)))
                p2 = model(*obs.args()).numpy()
                with patch.object(receiver, "smooth_shrink", shrink4):
                    p4 = model(*obs.args()).numpy()
                squared = (np.abs(np.stack((p2, p4)) - truth) ** 2).sum(axis=(-2, -1))
                errors[i, j, :, k] = squared.reshape(2, len(PATHS), TEST_DRAWS).transpose(1, 0, 2)
        print(f"Finished 11 SNR points at {ref} dB reference", flush=True)

    np.testing.assert_array_equal(power, archived_power)
    np.testing.assert_allclose(errors[..., 0, :], archived_errors, rtol=1e-11, atol=1e-12)
    assert np.isfinite(errors).all() and (power > 0).all()
    np.savez_compressed(OUT / "nmse_data.npz", squared_error=errors, channel_power=power,
                        reference_db=REFERENCES, snr_db=SNRS, fits=SEEDS, exponents=(2, 4),
                        path_settings=path_settings)
    print("Verified the p=2 errors and channel energies against the archived comparison.", flush=True)


if __name__ == "__main__":
    main()
