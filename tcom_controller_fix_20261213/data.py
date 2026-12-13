"""Observation-only training banks (copy of tcom_pilot_em_20261018/training_data.py).

Change: `path_mix`.
  'original' -> the original allocation and condition grid (half random 3..7, half
               fixed 2,4,8,12,16); regenerates the original bank bit for bit.
  'matched'  -> the deployment mix: 2 paths, 4 paths and U{3..7}, in equal thirds,
               evenly over SNR x reference.
Only Z, S, B and sigma2 leave the simulator; no channel is stored.
"""
import json
import time

import numpy as np
import torch

from sahure.data import Observations
from rydberg_sim.track_b_drivers import draw_L_k, track_b_spec
from rydberg_sim.monte_carlo import generate_channel_estimation_trial
from .protocol import BASE, ROOT, ORIGINAL_ROOT, sha, write_json, now

ALLOWED_FILES = ("z", "s", "b", "sigma2")


def condition_grid(path_mix):
    if path_mix == "original":
        paths = [None] + BASE["original_fixed_paths"]
    elif path_mix == "matched":
        paths = [2, 4, None]
    else:
        raise ValueError(path_mix)
    return [dict(snr=float(s), rsr=float(r), L=L) for s in BASE["snrs"]
            for r in BASE["rsrs"] for L in paths]


def allocation(count, seed, path_mix):
    grid = condition_grid(path_mix)
    if path_mix == "original":          # tcom_pilot_em_20261018/training_data.py:18-23, verbatim
        random_ids = [i for i, c in enumerate(grid) if c["L"] is None]
        fixed_ids = [i for i, c in enumerate(grid) if c["L"] is not None]
        ids = np.concatenate([np.resize(random_ids, count // 2),
                              np.resize(fixed_ids, count - count // 2)])
    else:                               # equal thirds over the three path groups
        ids = np.resize(np.arange(len(grid)), count)
    return np.random.default_rng(seed).permutation(ids)


def simulate_observation(i, seed, condition):
    """The simulator needs G internally; only observable arrays are returned."""
    L, K = condition["L"], BASE["K"]
    paths = draw_L_k(i, K, master_seed=seed) if L is None else (L,) * K
    spec = track_b_spec(P=BASE["generated_P"], n_trials=i + 1, N=BASE["N"], K=K, L=paths,
                        master_seed=seed, experiment="tcom_pilot_em_20261018")
    w = generate_channel_estimation_trial(spec, i, condition["snr"], condition["rsr"])
    return w.Z, w.S, w.B, w.sigma2


def bank_dir(path_mix, split):
    return ROOT / "training_data" / path_mix / split


def generate_set(path_mix, split):
    count, seed = BASE[f"{split}_cases"], BASE[f"{split}_data_seed"]
    out = bank_dir(path_mix, split)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    description = dict(split=split, count=count, seed=seed, P=BASE["generated_P"], path_mix=path_mix)
    if manifest.exists():
        old = json.loads(manifest.read_text())
        assert old["description"] == description
        for name, digest in old["file_hashes"].items():
            assert sha(out / name) == digest, f"changed bank file {name}"
        return old
    N, K, P = BASE["N"], BASE["K"], BASE["generated_P"]
    specs = {"z": ((count, N, P), "float32"), "s": ((count, K, P), "complex64"),
             "b": ((count, N, P), "complex64"), "sigma2": ((count,), "float32")}
    arrays = {name: np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dt, shape=shape)
              for name, (shape, dt) in specs.items()}
    ids = allocation(count, seed, path_mix)
    grid = condition_grid(path_mix)
    start = time.perf_counter()
    for i, cid in enumerate(ids):
        for name, value in zip(arrays, simulate_observation(i, seed, grid[int(cid)])):
            arrays[name][i] = value
    for x in arrays.values():
        x.flush()
    np.save(out / "conditions.npy", ids)
    hashes = {p.name: sha(p) for p in sorted(out.glob("*.npy"))}
    result = dict(description=description, condition_grid=grid,
                  condition_counts=np.bincount(ids, minlength=len(grid)).tolist(), file_hashes=hashes,
                  generated_at=now(), generation_seconds=time.perf_counter() - start,
                  contents="observations plus design stratum IDs; no channel or truth files")
    if path_mix == "original":
        ref = json.loads((ORIGINAL_ROOT / "training_data" / split / "manifest.json").read_text())
        result["matches_original_bank"] = ref["file_hashes"] == hashes
    write_json(manifest, result)
    return result


LOADED_FILES = []          # runtime record for the no-truth gate (R4)


def load_set(path_mix, split):
    out = bank_dir(path_mix, split)
    values = []
    for key in ALLOWED_FILES:
        LOADED_FILES.append(key)
        values.append(torch.from_numpy(np.load(out / f"{key}.npy", allow_pickle=False)))
    LOADED_FILES.append("conditions")
    return Observations(*values), np.load(out / "conditions.npy", allow_pickle=False)


def split_indices(count, seed):
    """tcom_pilot_em_20261018/training_data.py:76-78, verbatim (context30 part)."""
    order = torch.rand(count, BASE["generated_P"], generator=torch.Generator().manual_seed(seed)).argsort(-1)
    return order[:, :30], order[:, 30:]


def paired_split(obs, seed):
    c30, held = split_indices(len(obs), seed)
    return obs.columns(c30), obs.columns(held)
