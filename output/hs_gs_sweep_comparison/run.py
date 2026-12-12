"""Paired HS-GS validation at three SNRs and reference strengths."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
sys.path.insert(0, str(REPO))
from gdap_comparison.controls import fit_rician, heldout_scores, select_rank, spectral_initial
from tcom_incumbent_guard_20261019.risk_data import make_anchor

REFERENCES = (5, 12, 20)
SNRS = (-5, 5, 15)
PATH_COUNTS = (2, 4, None)
SWEEPS = (1, 4, 8)
DRAWS = 24
SEED = 20261211071
SELECTION_STEPS = 25
REFIT_STEPS = 100


def rank_scores(z, s, b, variance, sweeps):
    z_fit, s_fit, b_fit = z[..., :21], s[..., :21], b[..., :21]
    z_hold, s_hold, b_hold = z[..., 21:], s[..., 21:], b[..., 21:]
    start = spectral_initial(z_fit, s_fit, b_fit)
    scores = []
    for rank in range(1, (z.shape[-2] + 1) // 2 + 1):
        fitted, _ = fit_rician(
            z_fit, s_fit, b_fit, variance, start, np.full(len(z), rank),
            steps=SELECTION_STEPS, sweeps=sweeps,
        )
        scores.append(heldout_scores(z_hold, s_hold, b_hold, variance, fitted)[0])
    scores = np.column_stack(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Rank selection produced nonfinite scores")
    return scores


def evaluate(job):
    reference, snr, paths = job
    bank = make_anchor(SEED, range(DRAWS), paths, reference, snrs=(snr,), truth=True)
    z = bank["z_by_snr"][0, ..., :30]
    s, b = bank["s"][..., :30], bank["b"][..., :30]
    variance = bank["anchor_variance"] * 10 ** ((float(bank["anchor_snr_db"]) - snr) / 10)
    assert z.shape == (DRAWS, 32, 30) and s.shape == (DRAWS, 3, 30)
    start = spectral_initial(z, s, b)
    errors, ranks = [], []
    for sweeps in SWEEPS:
        scores = rank_scores(z, s, b, variance, sweeps)
        rank = 1 + np.argmin(scores, axis=1)
        if job == (REFERENCES[0], SNRS[0], PATH_COUNTS[0]) and sweeps in (1, 4):
            sl = slice(0, 2)
            reference_rank, diagnostics = select_rank(
                z[sl], s[sl], b[sl], variance[sl], f"hs{sweeps}", selection_steps=SELECTION_STEPS
            )
            np.testing.assert_allclose(scores[sl], diagnostics["scores"], rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(rank[sl], reference_rank)
        estimate, _ = fit_rician(
            z, s, b, variance, start, rank, steps=REFIT_STEPS, sweeps=sweeps,
        )
        errors.append(np.sum(np.abs(estimate - bank["g"]) ** 2, axis=(1, 2)))
        ranks.append(rank)
    energy = np.sum(np.abs(bank["g"]) ** 2, axis=(1, 2))
    return job, np.stack(errors), energy, np.stack(ranks)


def main():
    jobs = tuple(product(REFERENCES, SNRS, PATH_COUNTS))
    with ProcessPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(evaluate, jobs))
    shape = (len(REFERENCES), len(SNRS), len(PATH_COUNTS))
    errors = np.stack([result[1] for result in results]).reshape(*shape, len(SWEEPS), DRAWS)
    energy = np.stack([result[2] for result in results]).reshape(*shape, DRAWS)
    ranks = np.stack([result[3] for result in results]).reshape(errors.shape)
    assert np.isfinite(errors).all() and (energy > 0).all()
    np.savez_compressed(
        OUT / "nmse_data.npz", errors=errors, energy=energy, ranks=ranks,
        references=REFERENCES, snrs=SNRS, sweeps=SWEEPS,
        paths=("2", "4", "random 3–7"), seed=SEED,
    )
    per_path = 10 * np.log10(errors.sum(axis=-1) / energy.sum(axis=-1)[..., None])
    means = per_path.mean(axis=2)
    with (OUT / "nmse.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("reference_db", "snr_db", "hankel_sweeps", "nmse_db"))
        for i, reference in enumerate(REFERENCES):
            for j, snr in enumerate(SNRS):
                for k, sweeps in enumerate(SWEEPS):
                    writer.writerow((reference, snr, sweeps, f"{means[i, j, k]:.8f}"))


if __name__ == "__main__":
    main()
