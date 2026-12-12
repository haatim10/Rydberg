"""Audit the frozen starts and a diagnostic EM-only continuation.

Run from the repository root: python paper/letter_analysis/run_convergence.py
The 40-step diagnostic tail is forced equally in every cell. It is not the
receiver's routed tail and does not include the final filter or recovery gate.
"""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tcom_followups_20261017.common import sha, world_batch
from tcom_pilot_em_20261018 import continuation
from tcom_runtime_bypass_20261017.sparse_fast import spectral_initial
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path, global_path, load_starts

DATA_SEED = 2026111607
CHANNELS = 64
SNRS = (10., 31.25, 45.)
RSRS = (5., 12., 20.)
TAIL = 40
TOL = 1e-10


def audit_cell(obs, truth, starts, family):
    z, s, b, v = (tensor.numpy() for tensor in obs.args())
    sh = s.conj().swapaxes(-1, -2)
    gram = s @ sh
    op = np.linalg.solve(gram.swapaxes(-1, -2), sh.swapaxes(-1, -2)).swapaxes(-1, -2)

    def loss(g):
        return continuation.nll(z, g @ s + b, v).mean((-2, -1))

    def metrics(g):
        mu = g @ s + b
        q = continuation.posterior(z, mu, v)
        gradient = 2 * ((mu - q) @ sh) / (v[:, None, None] * z.shape[-2] * z.shape[-1])
        error = np.sum(np.abs(g - truth)**2, axis=(-2, -1))
        return loss(g), error, np.linalg.norm(gradient, axis=(-2, -1))

    trace_metrics = []
    initial_energy = float(np.sum(np.abs(truth)**2) * len(SEEDS))
    changes = {name: [] for name in ("relaxed_em", "hankel", "full_stage", "tail")}
    for seed in SEEDS:
        model = starts.adaptive[seed] if family == "adaptive" else starts.global_[seed]
        estimate, trace = model.estimate(obs, diagnostics=True)
        g = spectral_initial(z, s, b)
        results = [metrics(g)]
        for step in trace:
            previous = loss(g)
            q = continuation.posterior(z, g @ s + b, v)
            dc = g + float(step["gamma"]) * ((q - b) @ op - g)
            g = step["g"].numpy()
            before, after = loss(dc), loss(g)
            changes["relaxed_em"].append((before - previous) / (1 + np.abs(previous)))
            changes["hankel"].append((after - before) / (1 + np.abs(before)))
            changes["full_stage"].append((after - previous) / (1 + np.abs(previous)))
            results.append(metrics(g))
        np.testing.assert_array_equal(g, estimate.numpy())
        tail, audit = continuation.trajectory(obs, estimate, range(TAIL + 1), audit=True)
        nll = np.array(audit["nll_history"])
        changes["tail"].append(np.diff(nll, axis=0).ravel() / (1 + np.abs(nll[:-1])).ravel())
        results.extend(metrics(tail[i].numpy()) for i in range(1, TAIL + 1))
        trace_metrics.append(results)

    nll, errors, gradients = np.moveaxis(np.asarray(trace_metrics), 2, 0)
    increases = {}
    for name, pieces in changes.items():
        delta = np.concatenate(pieces)
        increases[name] = {"count": int(np.sum(delta > TOL)), "total": int(delta.size),
                           "max_relative_increase": float(np.maximum(delta.max(), 0))}
    assert increases["relaxed_em"]["count"] == increases["tail"]["count"] == 0
    return {
        "family": family,
        "mean_nll": nll.mean(axis=(0, 2)).tolist(),
        "nmse_db": (10 * np.log10(errors.sum(axis=(0, 2)) / initial_energy)).tolist(),
        "median_gradient_norm_of_mean_nll": np.median(gradients, axis=(0, 2)).tolist(),
        "increases": increases,
    }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    starts = load_starts()
    cells = []
    for snr in SNRS:
        for rsr in RSRS:
            obs, truth, _ = world_batch(DATA_SEED, range(CHANNELS), snr, rsr)
            metrics = audit_cell(obs, truth, starts, "adaptive" if snr <= 30 else "global")
            cells.append(dict(snr_db=snr, rsr_db=rsr, **metrics))
    checkpoints = [maker(seed) for maker in (adaptive_path, global_path) for seed in SEEDS]
    output = {
        "data_seed": DATA_SEED, "channels_per_cell": CHANNELS, "fit_seeds": SEEDS,
        "n_k_p": [32, 3, 30], "path_regime": "3–7 random paths independently per user",
        "stages": "0 spectral, 1–10 frozen structured stages, 11–50 extra EM only",
        "relative_increase_tolerance": TOL, "cells": cells,
        "checkpoint_sha256": {str(p.relative_to(HERE.parents[1])): sha(p) for p in checkpoints},
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
    }
    (HERE / "convergence_diagnostic.json").write_text(json.dumps(output, indent=2) + "\n")
    totals = {name: [sum(c["increases"][name][key] for c in cells)
                     for key in ("count", "total")] for name in cells[0]["increases"]}
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
