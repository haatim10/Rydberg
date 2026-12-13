"""Shared pieces for the pilot-calibrated threshold experiment.

The receiver re-expression with a threshold override is reused from
scratch/oracle_tau/core.py (stage-by-stage copy of sahure/model.py:35-89 that
was verified bit-identical in reports/oracle_tau/gates.json, gate G1).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scratch/oracle_tau"))
sys.path.insert(0, str(REPO))

from core import load_models, context, run, sq_error, energy  # noqa: E402
from sahure.data import Observations  # noqa: E402
from sahure.math import nll  # noqa: E402
from tcom_incumbent_guard_20261019.risk_data import make_anchor, observed  # noqa: E402

PROTOCOL = HERE / "protocol.json"
PATHS = (2, 4, None)
PATH_NAMES = ("2", "4", "random 3-7")


def protocol():
    return json.loads(PROTOCOL.read_text())


def candidates(p):
    """33 grid values followed by the identity option (encoded as NaN)."""
    return np.r_[np.array(p["grid_c"], dtype=float), np.nan]


def calibration_block(p, ref, snr):
    """30 input + 9 withheld pilots, observation-only (truth=False)."""
    banks = [make_anchor(p["calibration_seed"], range(p["calibration_draws_per_path"]), L, ref,
                         snrs=(snr,), heldout_count=9, truth=False) for L in PATHS]
    blocks = [observed(bank, snr, P=39) for bank in banks]
    obs = Observations(*(torch.cat(v) for v in zip(*(b.args() for b in blocks))))
    z, s, b, v = obs.args()
    fit = Observations(z[..., :30], s[..., :30], b[..., :30], v)
    held = Observations(z[..., 30:], s[..., 30:], b[..., 30:], v)
    return fit, held


def test_block(p, ref, snr):
    """30 input pilots; truth used only for NMSE."""
    banks = [make_anchor(p["test_seed"], range(p["test_draws_per_path"]), L, ref,
                         snrs=(snr,), heldout_count=1, truth=True) for L in PATHS]
    blocks = [observed(bank, snr, P=30) for bank in banks]
    obs = Observations(*(torch.cat(v) for v in zip(*(b.args() for b in blocks))))
    truth = torch.tensor(np.concatenate([bank["g"] for bank in banks]), dtype=torch.complex128)
    return obs, truth


def grid_estimates(model, ctx, cands):
    """Estimates for every candidate: shape (B, J, N, K), one c shared by users and stages."""
    B, J, K = ctx.z.shape[0], len(cands), ctx.s.shape[1]
    rctx = ctx.repeat(J)
    c = torch.tensor(np.nan_to_num(cands, nan=1.0), dtype=torch.float64).repeat(B)[:, None]
    c = c.expand(-1, K).contiguous()
    ident = torch.tensor(np.isnan(cands)).repeat(B)[:, None].expand(-1, K).contiguous()
    g = run(model, rctx, c=c, identity=ident)
    return g.reshape(B, J, *g.shape[1:])


def constant_c_estimate(model, ctx, c_value):
    """Receiver with one c for all users and stages; NaN = identity filter."""
    B, K = ctx.z.shape[0], ctx.s.shape[1]
    ident = torch.full((B, K), bool(np.isnan(c_value)))
    c = torch.full((B, K), 1.0 if np.isnan(c_value) else float(c_value), dtype=torch.float64)
    return run(model, ctx, c=c, identity=ident)


def pooled_db(err, en, path_of):
    """Figure statistic: pool within each path group, dB, mean over groups."""
    return float(np.mean([10 * np.log10(err[path_of == g].sum() / en[path_of == g].sum())
                          for g in range(len(PATHS))]))
