"""Calibrate and compare five filtering variants of the frozen 30-pilot core."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
sys.path.insert(0, str(REPO))
from hybrid_optshrink.model import opt_filter
from sahure import model as receiver
from sahure.data import Observations
from sahure.math import nll
from sahure.train import load_model
from tcom_incumbent_guard_20261019.risk_data import make_anchor, observed
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path

REFERENCES = (5, 12, 20)
SNRS = tuple(np.arange(-10, 15.1, 2.5).tolist())
CALIBRATION_SNRS = SNRS[::2]
PATHS = (2, 4, None)
VARIANTS = ("filter_off", "smooth_fixed", "adaptive_tau", "adaptive_both", "optshrink")
RANKS = tuple(range(1, 16))
CALIBRATION_SEED = 20261211081
TEST_SEED = 20261211082
CALIBRATION_DRAWS = 16
TEST_DRAWS = 48


def write_json(name, payload):
    (OUT / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def make_banks(seed, draws, snrs, *, holdout, truth):
    return {
        (ref, paths): make_anchor(seed, range(draws), paths, ref, snrs=snrs,
                                  heldout_count=holdout, truth=truth)
        for ref, paths in product(REFERENCES, PATHS)
    }


def shared_block(banks, ref, snr, pilots):
    blocks = [observed(banks[ref, paths], snr, P=pilots) for paths in PATHS]
    return Observations(*(torch.cat(values) for values in zip(*(block.args() for block in blocks))))


def pilot_slice(obs, slots):
    z, s, b, variance = obs.args()
    return Observations(z[..., slots], s[..., slots], b[..., slots], variance)


def mean_stage_logits(model, observations):
    stages = []

    def collect(_module, _inputs, raw):
        stages.append(raw.mean(dim=(0, 1)))

    with model.net.register_forward_hook(collect):
        for obs in observations:
            model(*obs.args())
    return torch.stack(stages).reshape(len(observations), model.config.stages, 2).mean(0)


def estimate(model, observations, variant, stage_logits, rank=None):
    if variant == "adaptive_both":
        return model(*observations.args())
    if variant == "filter_off":
        with patch.object(model, "config", replace(model.config, structure="none")):
            return model(*observations.args())

    stage = 0

    def fix_controls(_module, _inputs, raw):
        nonlocal stage
        fixed = stage_logits[stage].expand_as(raw)
        stage += 1
        if variant == "adaptive_tau":
            return torch.stack((raw[..., 0], fixed[..., 1]), dim=-1)
        return fixed

    def optshrink(h, relative_tau):
        filtered, _ = opt_filter(h, torch.as_tensor(rank, device=h.device))
        return filtered, torch.zeros_like(relative_tau)

    with ExitStack() as stack:
        stack.enter_context(model.net.register_forward_hook(fix_controls))
        if variant == "optshrink":
            stack.enter_context(patch.object(receiver, "smooth_shrink", optshrink))
        result = model(*observations.args())
    assert stage == model.config.stages
    return result


def calibrate(models):
    banks = make_banks(CALIBRATION_SEED, CALIBRATION_DRAWS, CALIBRATION_SNRS,
                       holdout=9, truth=False)
    combined = [shared_block(banks, ref, snr, 39) for ref, snr in product(REFERENCES, CALIBRATION_SNRS)]
    fitting = [pilot_slice(obs, slice(0, 30)) for obs in combined]
    heldout = [pilot_slice(obs, slice(30, 39)) for obs in combined]
    constants = [mean_stage_logits(model, fitting) for model in models]
    scores = []
    for rank in RANKS:
        fit_scores = []
        for model, fixed in zip(models, constants):
            cell_scores = []
            for context, validation in zip(fitting, heldout):
                g = estimate(model, context, "optshrink", fixed, rank)
                val_z, val_s, val_b, variance = validation.args()
                cell_scores.append(nll(val_z, g @ val_s + val_b, variance).mean().item())
            fit_scores.append(float(np.mean(cell_scores)))
        scores.append(float(np.mean(fit_scores)))
    rank = RANKS[int(np.argmin(scores))]
    write_json("calibration.json", {
        "seed": CALIBRATION_SEED,
        "fixed_logits_by_fit_and_stage": dict(zip(SEEDS, (values.tolist() for values in constants))),
        "optshrink_rank": rank, "heldout_mean_nll_by_rank": dict(zip(RANKS, scores)),
    })
    return constants, rank


def verify_controls(model, obs, fixed, rank):
    direct = model(*obs.args(), gate_override=0.0)
    torch.testing.assert_close(estimate(model, obs, "filter_off", fixed), direct)
    for variant in ("smooth_fixed", "adaptive_tau", "optshrink"):
        with patch.object(receiver, "unhankel", side_effect=receiver.unhankel) as folding:
            result = estimate(model, obs, variant, fixed, rank)
        assert folding.call_count == model.config.stages and torch.isfinite(result).all()
    with patch.object(receiver, "smooth_shrink", side_effect=receiver.smooth_shrink) as shrink:
        estimate(model, obs, "smooth_fixed", fixed)
        fixed_thresholds = torch.stack([call.args[1] for call in shrink.call_args_list])
    expected = (0.001 + torch.nn.functional.softplus(fixed[:, 0]))[:, None, None]
    torch.testing.assert_close(fixed_thresholds, expected.expand_as(fixed_thresholds))


def evaluate(models, constants, rank):
    banks = make_banks(TEST_SEED, TEST_DRAWS, SNRS, holdout=1, truth=True)
    errors = np.empty((len(REFERENCES), len(SNRS), len(PATHS), len(SEEDS),
                       len(VARIANTS), TEST_DRAWS))
    power = np.empty((len(REFERENCES), len(PATHS), TEST_DRAWS))
    for i, ref in enumerate(REFERENCES):
        truth = np.concatenate([banks[ref, paths]["g"] for paths in PATHS])
        power[i] = (np.abs(truth) ** 2).sum(axis=(-1, -2)).reshape(len(PATHS), TEST_DRAWS)
        for j, snr in enumerate(SNRS):
            obs = shared_block(banks, ref, snr, 30)
            assert obs.z.shape == (len(PATHS) * TEST_DRAWS, 32, 30)
            assert obs.s.shape == (len(PATHS) * TEST_DRAWS, 3, 30)
            for k, (model, fixed) in enumerate(zip(models, constants)):
                if i == j == k == 0:
                    verify_controls(model, obs.batch(slice(0, 2)), fixed, rank)
                for m, variant in enumerate(VARIANTS):
                    g = estimate(model, obs, variant, fixed, rank).numpy()
                    squared = (np.abs(g - truth) ** 2).sum(axis=(-1, -2))
                    errors[i, j, :, k, m, :] = squared.reshape(len(PATHS), TEST_DRAWS)
        print(f"Finished accuracy for reference {ref} dB", flush=True)
    assert np.isfinite(errors).all() and (power > 0).all()
    np.savez_compressed(
        OUT / "nmse_data.npz", squared_error=errors, channel_power=power, reference_db=REFERENCES,
        snr_db=SNRS, fits=SEEDS, variants=VARIANTS, path_settings=("2", "4", "random 3–7"),
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoints = [adaptive_path(seed) for seed in SEEDS]
    models = [load_model(path, dtype=torch.float64)[0].eval() for path in checkpoints]
    assert all(model.config.structure == "adaptive" and model.config.core == "em" and
               model.config.stages == 10 and not model.config.gate_one and not model.config.final_only
               for model in models)
    write_json("protocol.json", {
        "array_elements": 32, "users": 3, "input_pilots": 30, "reference_db": REFERENCES,
        "snr_db": SNRS, "path_settings": ("2", "4", "random 3–7"), "variants": VARIANTS,
        "calibration_seed": CALIBRATION_SEED, "calibration_snr_db": CALIBRATION_SNRS,
        "calibration_draws_per_path": CALIBRATION_DRAWS, "calibration_holdout_pilots": 9,
        "test_seed": TEST_SEED, "test_draws_per_path": TEST_DRAWS,
        "checkpoints_sha256": dict(zip(SEEDS, (sha256(path.read_bytes()).hexdigest() for path in checkpoints))),
        "schedule": "Freeze the mean preactivation outputs per fit and stage on calibration observations.",
        "rank": "One rank across stages, cases and fits. Select by minimum mean withheld Rician NLL.",
        "nmse": "Pool error and energy within each path setting and fit. Average their dB NMSE equally.",
    })
    constants, rank = calibrate(models)
    print(f"Calibration complete. Frozen OptShrink rank {rank}.", flush=True)
    evaluate(models, constants, rank)


if __name__ == "__main__":
    main()
