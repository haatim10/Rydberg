"""Post hoc control: give the unchanged learned stages the full sparse solution."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json

import compare
from compare import BASE, OUT, PATHS, SEEDS, STAGES, WARM_MAX_SNR
from compare import np, torch


@torch.inference_mode()
def evaluate(ref, snr, seed, draws, config):
    obs, truth = compare.paired_inputs(ref, snr, seed, draws)
    _, full_start = compare.sparse_start_and_final(obs, config)
    trace = [[compare.squared_error(stage, truth)
              for stage in compare.learned_with_start(model, obs, full_start)]
             for model in compare.models]
    errors = np.asarray(trace).reshape(len(SEEDS), STAGES, len(PATHS), draws)
    start = compare.squared_error(full_start, truth).reshape(len(PATHS), draws)
    assert np.isfinite(errors).all()
    return errors, start


def main():
    protocol = json.loads((BASE / "protocol.json").read_text())
    seed, draws = protocol["test_seed"], protocol["draws_per_path_setting"]
    refs = protocol["reference_db"]
    snrs = [snr for snr in protocol["snr_db"] if snr <= WARM_MAX_SNR]
    errors = np.empty((len(refs), len(snrs), len(SEEDS), STAGES, len(PATHS), draws))
    start = np.empty((len(refs), len(snrs), len(PATHS), draws))
    with ProcessPoolExecutor(max_workers=4, initializer=compare.init_worker) as executor:
        jobs = {}
        for (r, ref), (s, snr) in product(enumerate(refs), enumerate(snrs)):
            config = protocol["sparse_settings_by_reference_and_snr"][f"{ref:g}/{snr:g}"][1]
            jobs[executor.submit(evaluate, ref, snr, seed, draws, config)] = (r, s)
        for job in as_completed(jobs):
            r, s = jobs[job]
            errors[r, s], start[r, s] = job.result()

    with np.load(OUT / "nmse_data.npz", allow_pickle=False) as data:
        mask = data["snr_db"] <= WARM_MAX_SNR
        np.testing.assert_array_equal(data["snr_db"][mask], snrs)
        np.testing.assert_array_equal(data["reference_db"], refs)
        np.testing.assert_array_equal(data["fits"], SEEDS)
        np.testing.assert_allclose(start, data["sparse"][:, mask, 1], rtol=1e-10, atol=1e-12)
        power = data["channel_power"]
    base = (10 * np.log10(start.sum(-1) / power.sum(-1)[:, None, :])).mean(-1)
    denominator = power.sum(-1)[:, None, None, None, :]
    score = (10 * np.log10(errors.sum(-1) / denominator)).mean((2, 4))
    delta = score - base[..., None]
    rng = np.random.default_rng(20261212062)
    counts = rng.multinomial(draws, np.full(draws, 1 / draws), size=(4000, len(PATHS)))
    boot_power = np.einsum("rpd,bpd->brp", power, counts, optimize=True)
    boot_start = np.einsum("rspd,bpd->brsp", start, counts, optimize=True)
    boot_final = np.einsum("rsfpd,bpd->brsfp", errors[:, :, :, -1], counts, optimize=True)
    boot_base = (10 * np.log10(boot_start / boot_power[:, :, None, :])).mean(-1)
    boot_score = (10 * np.log10(boot_final / boot_power[:, :, None, None, :])).mean((-1, -2))
    stats = {
        "scope": "Post hoc check on the same low-SNR grid after the eight-round experiment.",
        "mean_final_delta_db_vs_full_sparse": float(delta[..., -1].mean()),
        "paired_mean_95_interval_db": np.quantile((boot_score - boot_base).mean((1, 2)), (0.025, 0.975)).tolist(),
        "cells_lower_nmse": int((delta[..., -1] < 0).sum()),
        "cells": int(base.size),
        "mean_delta_by_stage_db": delta.mean((0, 1)).tolist(),
        "final_delta_by_cell_db": delta[..., -1].tolist(),
        "reference_db": refs, "snr_db": snrs,
    }
    np.savez_compressed(OUT / "full_start_nmse_data.npz", errors=errors, start=start,
                        channel_power=power, reference_db=refs, snr_db=snrs, fits=SEEDS)
    (OUT / "full_start_check.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
