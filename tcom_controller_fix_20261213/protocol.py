"""Controller-fix study: frozen configuration and helpers.

Copied from tcom_pilot_em_20261018/training_protocol.py and extended with four
flags. Nothing in the original package is edited. With every flag at its
default the recipe is identical to the original context30 arm.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import tempfile

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/tcom_controller_fix_20261213"
REPORT = REPO / "reports/controller_fix"
ORIGINAL_ROOT = REPO / "results/tcom_pilot_em_20261018"

# Unchanged recipe items (tcom_pilot_em_20261018/training_protocol.py:286-300).
BASE = dict(N=32, K=3, generated_P=39, heldout_P=9, context=30, stages=10,
            train_cases=16384, val_cases=2048, epochs=20, batch_size=32, lr=1e-3,
            seeds=[9101, 9102, 9103], snrs=[-10, -5, 0, 5, 10, 15, 20], rsrs=[5, 12, 20],
            original_fixed_paths=[2, 4, 8, 12, 16], train_data_seed=2026101801,
            val_data_seed=2026101802, validation_mask_seed=2026101810,
            training_precision="float32/complex64", evaluation_precision="float64/complex128")

# Arms. Flags: loss_balance (Fix 1), path_mix (Fix 2), extra_noise_features (Fix 3),
# shrink_p (optional sharper shrinker).
ARMS = {
    "L3":          dict(loss_balance=True,  path_mix="matched",  extra_noise_features=True,  shrink_p=2),
    "L3-no-fix1":  dict(loss_balance=False, path_mix="matched",  extra_noise_features=True,  shrink_p=2),
    "L3-no-fix2":  dict(loss_balance=True,  path_mix="original", extra_noise_features=True,  shrink_p=2),
    "L3-no-fix3":  dict(loss_balance=True,  path_mix="matched",  extra_noise_features=False, shrink_p=2),
    "L3-p4":       dict(loss_balance=True,  path_mix="matched",  extra_noise_features=True,  shrink_p=4),
    "recipe":      dict(loss_balance=False, path_mix="original", extra_noise_features=False, shrink_p=2),
}
ARM_ORDER = ["L3", "L3-no-fix1", "L3-no-fix2", "L3-no-fix3", "L3-p4"]

TEST = dict(seed=20261213301, draws_per_path=48, path_groups=[2, 4, None],
            refs=[5, 12, 20], snrs_main=[-10, -5, 0, 5, 10, 15],
            snrs_figure=[-10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15])


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        temp = f.name
    os.replace(temp, path)


def snr_bin_from_sigma2(sigma2):
    """SNR bin index from the observable noise variance (sigma2 = K / SNR)."""
    import torch
    snr = 10 * torch.log10(BASE["K"] / sigma2.double())
    grid = torch.tensor(BASE["snrs"], dtype=torch.float64)
    idx = (snr[:, None] - grid).abs().argmin(-1)
    assert torch.all((snr - grid[idx]).abs() < 1e-3), "sigma2 does not map to a grid SNR"
    return idx
