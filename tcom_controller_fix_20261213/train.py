"""Resumable context30 training (copy of tcom_pilot_em_20261018/training.py:35-166).

Changes, all behind arm flags:
  loss_balance: per-case withheld NLL is weighted by a fixed per-SNR-bin weight
      w_b proportional to 1 / ||grad of bin b's mean NLL|| at the seed's initial model,
      measured on a fixed calibration sample of training cases (64 per bin). Weights
      are normalized to mean 1 over bins. Batch loss = sum_i w_bin(i) * nll_i / B.
      The SNR bin comes from the observable sigma2. Checkpoint selection uses the
      same weights over validation strata means.
  path_mix: which bank is used (data.py).
  extra_noise_features / shrink_p: model.py.
No channel truth is loaded anywhere in this file.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from sahure.math import nll
from .model import FixedHankelEstimator, FixConfig
from .protocol import BASE, ROOT, ARMS, write_json, now, snr_bin_from_sigma2
from . import data as D

NBINS = len(BASE["snrs"])


def model_state_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def feature_constants(path_mix):
    """Standardization of the extra features from the training bank's observables only."""
    train, _ = D.load_set(path_mix, "train")
    v = train.sigma2.double()
    logv = v.log()
    lrnr = (train.b.abs().double().square().mean((-2, -1)) / v).log()
    return dict(logv_mean=float(logv.mean()), logv_std=float(logv.std()),
                lrnr_mean=float(lrnr.mean()), lrnr_std=float(lrnr.std()))


def initialize_model(seed, flags, consts):
    torch.manual_seed(seed)
    cfg = FixConfig(stages=BASE["stages"], extra_noise_features=flags["extra_noise_features"],
                    shrink_p=flags["shrink_p"], **(consts if flags["extra_noise_features"] else {}))
    return FixedHankelEstimator(cfg)


def per_case_nll(model, a, b):
    g = model(*a.args())
    return nll(b.z, g @ b.s + b.b, b.sigma2).mean((-2, -1))


def calibration_sample(train, seed, per_bin=64, offset=0):
    """Fixed sample of training cases: cases [offset, offset+per_bin) of each SNR bin in bank order."""
    bins = snr_bin_from_sigma2(train.sigma2)
    ids = torch.cat([torch.nonzero(bins == k)[offset:offset + per_bin, 0] for k in range(NBINS)])
    c30, held = D.split_indices(len(train), seed + 10000)          # epoch-1 mask of this seed
    batch = train.batch(ids)
    return batch.columns(c30[ids]), batch.columns(held[ids]), bins[ids]


def bin_shares(model, a, b, bins, weights):
    """Per-bin share of the weighted loss and of the weighted gradient norm."""
    params = [p for p in model.parameters()]
    losses, norms = [], []
    n = len(bins)
    for k in range(NBINS):
        m = bins == k
        ak, bk = a.batch(m), b.batch(m)
        lk = weights[k] * per_case_nll(model, ak, bk).sum() / n
        grads = torch.autograd.grad(lk, params)
        norms.append(float(torch.sqrt(sum((g.double() ** 2).sum() for g in grads))))
        losses.append(float(lk.detach()))
    losses, norms = np.array(losses), np.array(norms)
    return dict(loss_share=(losses / losses.sum()).tolist(), grad_share=(norms / norms.sum()).tolist(),
                grad_norm=norms.tolist(), grad_spread=float(norms.max() / norms.min()))


def balance_weights(model, train, seed):
    a, b, bins = calibration_sample(train, seed)
    ones = np.ones(NBINS)
    raw = bin_shares(model, a, b, bins, ones)["grad_norm"]
    w = 1.0 / np.array(raw)
    return w / w.mean()


@torch.no_grad()
def validate(model, context, heldout, conditions, n_strata, stratum_bin, weights):
    model.eval()
    scores = []
    for start in range(0, len(context), BASE["batch_size"]):
        ids = slice(start, start + BASE["batch_size"])
        scores.append(per_case_nll(model, context.batch(ids), heldout.batch(ids)))
    values = torch.cat(scores).double()
    ids = torch.as_tensor(conditions, dtype=torch.long)
    count = torch.bincount(ids, minlength=n_strata)
    assert torch.all(count > 0), "missing validation stratum"
    strata = torch.zeros(n_strata, dtype=torch.float64).scatter_add_(0, ids, values) / count
    assert torch.isfinite(strata).all()
    plain = float(strata.mean())
    w = torch.as_tensor(weights, dtype=torch.float64)[torch.as_tensor(stratum_bin)]
    balanced = float((w * strata).sum() / w.sum())
    return plain, balanced, strata.tolist()


def save(state, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def run(arm, seed, epochs=None, out_root=None):
    flags = ARMS[arm]
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:          # already set in this process
        pass
    epochs = BASE["epochs"] if epochs is None else epochs
    mix = flags["path_mix"]
    train, _ = D.load_set(mix, "train")
    val, conditions = D.load_set(mix, "val")
    grid = D.condition_grid(mix)
    stratum_bin = [BASE["snrs"].index(int(c["snr"])) for c in grid]
    vctx, vhold = D.paired_split(val, BASE["validation_mask_seed"])
    consts = feature_constants(mix) if flags["extra_noise_features"] else {}
    out = Path(out_root or ROOT / "checkpoints" / arm / f"seed_{seed}")
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    model = initialize_model(seed, flags, consts)
    initial_digest = model_state_digest(model)
    opt = torch.optim.Adam(model.parameters(), lr=BASE["lr"])
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["flags"] == flags and state["initial_state_sha256"] == initial_digest
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        weights = np.array(state["bin_weights"])
    else:
        if flags["loss_balance"]:
            weights = balance_weights(model, train, seed)
        else:
            weights = np.ones(NBINS)
        plain, balanced, strata = validate(model, vctx, vhold, conditions, len(grid), stratum_bin, weights)
        score = balanced if flags["loss_balance"] else plain
        state = dict(arm=arm, flags=flags, seed=seed, model_config=asdict(model.config),
                     initial_state_sha256=initial_digest, bin_weights=weights.tolist(),
                     feature_constants=consts, epoch=0, best_score=score, best_epoch=0,
                     model=model.state_dict(), optimizer=opt.state_dict(), history=[],
                     val_plain=plain, val_balanced=balanced, parameters=sum(p.numel() for p in model.parameters()))
        save(state, out / "best.pt")
        save(state, latest)
    w_t = torch.as_tensor(weights, dtype=torch.float32)
    for epoch in range(epochs):
        if state["epoch"] > epoch:
            continue
        c30, held_cols = D.split_indices(len(train), seed + 10000 + epoch)
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + 20000 + epoch))
        tick = time.perf_counter()
        total, total_plain = 0.0, 0.0
        model.train()
        for start in range(0, len(train), BASE["batch_size"]):
            ids = order[start:start + BASE["batch_size"]]
            opt.zero_grad(set_to_none=True)
            batch = train.batch(ids)
            a, held = batch.columns(c30[ids]), batch.columns(held_cols[ids])
            per = per_case_nll(model, a, held)
            if flags["loss_balance"]:
                l = (w_t[snr_bin_from_sigma2(batch.sigma2)] * per).sum() / len(ids)
            else:
                l = per.mean()
            assert torch.isfinite(l), "nonfinite training loss"
            l.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            opt.step()
            total += float(l.detach()) * len(ids)
            total_plain += float(per.detach().mean()) * len(ids)
        seconds = time.perf_counter() - tick
        plain, balanced, strata = validate(model, vctx, vhold, conditions, len(grid), stratum_bin, weights)
        score = balanced if flags["loss_balance"] else plain
        improved = score < state["best_score"]
        state["history"].append(dict(epoch=epoch + 1, train_loss=total / len(train),
                                     train_nll=total_plain / len(train), val_plain=plain,
                                     val_balanced=balanced, selection_score=score, seconds=seconds))
        state.update(epoch=epoch + 1, model=model.state_dict(), optimizer=opt.state_dict(),
                     val_plain=plain, val_balanced=balanced, val_strata=strata)
        if improved:
            state.update(best_score=score, best_epoch=epoch + 1)
            save(state, out / "best.pt")
        save(state, latest)
        write_json(out / "history.json", state["history"])
        with open(out / "history.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(state["history"][0]))
            wr.writeheader()
            wr.writerows(state["history"])
        print(json.dumps(dict(arm=arm, seed=seed, epoch=epoch + 1, score=score, best=state["best_score"],
                              best_epoch=state["best_epoch"], seconds=round(seconds, 1))), flush=True)
    write_json(out / "status.json", dict(state="complete", at=now(), epochs=state["epoch"],
                                         best_epoch=state["best_epoch"], best_score=state["best_score"]))
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    run(a.arm, a.seed)


if __name__ == "__main__":
    main()
