"""Oracle-tau diagnostic: a stage-by-stage re-expression of the frozen receiver.

Nothing here edits receiver code. `stage()` repeats the operations of
`sahure.model.AdaptiveHankelEstimator.forward` (sahure/model.py:35-89) using the
same library functions, and adds three hooks:

* ``c``         replaces the controller's relative threshold c = tau / s
                (shape (B, K)); beta, gamma_t and the initializer stay as trained.
* ``identity``  boolean (B, K): skip the filter for that user (filtered = dc).
* ``shrink``    'smooth' (repository lambda^3/(lambda^2+tau^2)),
                'p4'     (lambda * lambda^4/(lambda^4+tau^4)),
                'hard'   (keep the top ``rank`` singular values).

Gate G1 checks that ``c=None`` / passthrough reproduces the receiver.
Everything is float64/complex128.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sahure.data import Observations  # noqa: E402
from sahure.math import (posterior_field, right_solve, spectral_initial,  # noqa: E402
                         hankel, unhankel, smooth_shrink)
from sahure.train import load_model  # noqa: E402
from tcom_incumbent_guard_20261019.risk_data import make_anchor, observed  # noqa: E402
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path  # noqa: E402

TEST_SEED = 20261211082          # output/learned_filter_variants/run.py:39
DRAWS = 48                       # per path setting, run.py:41
PATHS = (2, 4, None)             # run.py:35 ; None = U{3..7} per user
REFS = (5, 20)
SNRS = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0)
LOW_SNRS = (-10.0, -5.0, 0.0, 5.0)
GRID = np.logspace(-3, 2, 33)    # c grid; "identity" handled separately
OUT = REPO / "reports/oracle_tau"
CACHE = OUT / "cache"


def load_models():
    models = [load_model(adaptive_path(seed), dtype=torch.float64)[0].eval() for seed in SEEDS]
    for m in models:
        c = m.config
        assert c.structure == "adaptive" and c.core == "em" and c.stages == 10
        assert not c.gate_one and not c.final_only
    return models


def setting_data(ref, snr):
    """Exactly the Fig. 2 regeneration (output/matched_receiver_nmse/run.py:51-56)."""
    banks = [make_anchor(TEST_SEED, range(DRAWS), paths, ref, snrs=(snr,),
                         heldout_count=1, truth=True) for paths in PATHS]
    blocks = [observed(bank, snr, P=30) for bank in banks]
    obs = Observations(*(torch.cat(v) for v in zip(*(blk.args() for blk in blocks))))
    truth = torch.tensor(np.concatenate([bank["g"] for bank in banks]), dtype=torch.complex128)
    return obs, truth


@dataclass
class Context:
    z: torch.Tensor
    s: torch.Tensor
    b: torch.Tensor
    v: torch.Tensor
    gram: torch.Tensor
    noise_proxy: torch.Tensor
    g0: torch.Tensor

    def repeat(self, r):
        """Repeat every realization r times (realization-major: index = i*r + j)."""
        rep = lambda x: x.repeat_interleave(r, dim=0)
        return Context(*(rep(getattr(self, f)) for f in
                         ("z", "s", "b", "v", "gram", "noise_proxy", "g0")))

    def select(self, idx):
        return Context(*(getattr(self, f)[idx] for f in
                         ("z", "s", "b", "v", "gram", "noise_proxy", "g0")))


def context(obs):
    z, s, b, v = obs.args()
    g0 = spectral_initial(z, s, b)
    gram = s @ s.mH
    eye = torch.eye(s.shape[1], dtype=s.dtype).expand(s.shape[0], -1, -1)
    noise_proxy = v * torch.linalg.solve(gram, eye).diagonal(dim1=-2, dim2=-1).real.sum(-1) / s.shape[1]
    return Context(z, s, b, v, gram, noise_proxy, g0)


def _svd_shrink(h, c, kind, rank):
    q = min(h.shape[-2:])
    scale = (h.abs().square().sum((-2, -1)) / q).clamp_min(1e-24).sqrt()
    hn = h / scale[..., None, None]
    u, sv, vh = torch.linalg.svd(hn, full_matrices=False)
    if kind == "p4":
        t4 = c.pow(4)[..., None]
        f = sv * sv.pow(4) / (sv.pow(4) + t4)
    elif kind == "hard":
        mask = torch.arange(sv.shape[-1]) < rank[..., None]
        f = sv * mask
    else:
        raise ValueError(kind)
    return (u * f.to(u.dtype)[..., None, :]) @ vh * scale[..., None, None]


def controller(model, t, ctx, dc, h):
    """sahure/model.py:59-75, verbatim operations."""
    s, z, b, v = ctx.s, ctx.z, ctx.b, ctx.v
    sv = torch.linalg.svdvals(h)
    cap = sv.shape[-1]
    weights = sv / sv.sum(-1, keepdim=True).clamp_min(1e-12)
    ent = -(weights * weights.clamp_min(1e-12).log()).sum(-1)
    residual = ((z - (dc @ s + b).abs()).square().mean((-2, -1)) / v).log1p()
    power = dc.abs().square().mean(-2).clamp_min(1e-12)
    expand = lambda x: x[:, None].expand(-1, s.shape[1])
    const = lambda val: torch.full_like(ent, val)
    features = torch.stack((ent.exp() / cap, weights[..., 0], weights[..., -((cap + 1) // 2):].sum(-1),
                            expand(residual), (ctx.noise_proxy[:, None] / power).log1p(),
                            const(s.shape[-1] / (2 * s.shape[1])), const(math.log(cap)),
                            const((t + 1) / model.config.stages)), dim=-1)
    raw = model.net(features)
    rel = .001 + torch.nn.functional.softplus(raw[..., 0])
    beta = torch.sigmoid(raw[..., 1])
    return rel, beta, sv


def stage(model, ctx, t, g, c=None, identity=None, shrink="smooth", rank=None,
          beta_zero=False, want=False):
    """One receiver stage. Returns new g (and controller rel/beta/svals if want)."""
    s, z, b, v = ctx.s, ctx.z, ctx.b, ctx.v
    gamma = 2 * torch.sigmoid(model.steps[t])
    mu = g @ s + b
    qfield = posterior_field(z, mu, v)
    dc = g + gamma * (right_solve((qfield - b) @ s.mH, ctx.gram) - g)
    h = hankel(dc.mT)
    rel_ctrl, beta, sv = controller(model, t, ctx, dc, h)
    rel = rel_ctrl if c is None else c
    if shrink == "smooth":
        hs, _ = smooth_shrink(h, rel)
    else:
        hs = _svd_shrink(h, rel, shrink, rank)
    if identity is not None:
        hs = torch.where(identity[..., None, None], h, hs)
    structured = unhankel(hs).mT
    if beta_zero:
        beta = torch.zeros_like(beta)
    g = dc + beta[:, None, :] * (structured - dc)
    if want:
        return g, dict(rel=rel_ctrl, beta=beta, sv=sv, dc=dc)
    return g


def run(model, ctx, c=None, identity=None, shrink="smooth", rank=None, beta_zero=False,
        trace=False):
    """Full 10-stage run. c / identity / rank may be (B,K) or (T,B,K) (per stage)."""
    g = ctx.g0
    rels, betas = [], []
    T = model.config.stages
    pick = lambda x, t: None if x is None else (x[t] if x.ndim == 3 else x)
    for t in range(T):
        g, info = stage(model, ctx, t, g, pick(c, t), pick(identity, t), shrink, pick(rank, t),
                        beta_zero, want=True)
        rels.append(info["rel"])
        betas.append(info["beta"])
    if trace:
        return g, torch.stack(rels), torch.stack(betas)
    return g


def sq_error(g, truth):
    return (g - truth).abs().square().sum((-2, -1))


def energy(truth):
    return truth.abs().square().sum((-2, -1))


def fig2_stat(err, en, axis_trials=-1):
    """Fig. 2 statistic: pool error and energy within each path setting (and fit),
    convert to dB, then average the dB values equally.

    err: (..., 144) per-trial squared error; en: (144,) energy. Returns (...) dB
    averaged over the three path settings (caller averages over fits).
    """
    err = np.asarray(err)
    e = err.reshape(*err.shape[:-1], len(PATHS), DRAWS).sum(-1)
    p = np.asarray(en).reshape(len(PATHS), DRAWS).sum(-1)
    return (10 * np.log10(e / p)).mean(-1)
