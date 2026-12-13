"""Copy of sahure/model.py (EM core, adaptive structure) with two flags.

extra_noise_features: append standardized log sigma2 and standardized log
    reference-to-noise power (mean |B|^2 / sigma2). Both are receiver inputs; neither
    depends on the current estimate or on channel truth. Input 8 -> 10.
shrink_p: 2 = repository smooth shrink sigma^3/(sigma^2+tau^2) (sahure/math.py:86);
    4 = sigma * sigma^4/(sigma^4+tau^4), computed by a linear solve (no SVD gradients).
With extra_noise_features=False and shrink_p=2 the forward pass is the original.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn

from sahure.math import posterior_field, right_solve, spectral_initial, hankel, unhankel, smooth_shrink


@dataclass(frozen=True)
class FixConfig:
    stages: int = 10
    extra_noise_features: bool = False
    shrink_p: int = 2
    # standardization constants for the extra features (fixed from the training bank's
    # observable sigma2 and B; see train.py feature_constants)
    logv_mean: float = 0.0
    logv_std: float = 1.0
    lrnr_mean: float = 0.0
    lrnr_std: float = 1.0


def smooth_shrink_p4(h, relative_tau):
    """sigma -> sigma^5/(sigma^4+tau^4) with the same normalization as smooth_shrink."""
    q = min(h.shape[-2:])
    scale = (h.abs().square().sum((-2, -1)) / q).clamp_min(1e-24).sqrt()
    hn = h / scale[..., None, None]
    t4 = relative_tau.pow(4)[..., None, None]
    eye = torch.eye(h.shape[-1], dtype=h.dtype, device=h.device)
    g = hn.mH @ hn
    out = hn - t4 * torch.linalg.solve(g @ g + t4 * eye, hn.mH).mH
    return out * scale[..., None, None], relative_tau * scale


class FixedHankelEstimator(nn.Module):
    def __init__(self, config=FixConfig()):
        super().__init__()
        self.config = config
        self.steps = nn.Parameter(torch.zeros(config.stages))
        bias = torch.tensor([math.log(math.expm1(.099)), math.log(.1 / .9)])
        n_in = 8 + (2 if config.extra_noise_features else 0)
        self.net = nn.Sequential(nn.Linear(n_in, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(bias)

    def features(self, t, z, s, b, sigma2, dc, h, noise_proxy):
        """sahure/model.py:59-69 plus the optional extra noise features."""
        sv = torch.linalg.svdvals(h)
        cap = sv.shape[-1]
        weights = sv / sv.sum(-1, keepdim=True).clamp_min(1e-12)
        ent = -(weights * weights.clamp_min(1e-12).log()).sum(-1)
        residual = ((z - (dc @ s + b).abs()).square().mean((-2, -1)) / sigma2).log1p()
        power = dc.abs().square().mean(-2).clamp_min(1e-12)
        expand = lambda x: x[:, None].expand(-1, s.shape[1])
        const = lambda v: torch.full_like(ent, v)
        cols = [ent.exp() / cap, weights[..., 0], weights[..., -((cap + 1) // 2):].sum(-1),
                expand(residual), (noise_proxy[:, None] / power).log1p(),
                const(s.shape[-1] / (2 * s.shape[1])), const(math.log(cap)),
                const((t + 1) / self.config.stages)]
        if self.config.extra_noise_features:
            c = self.config
            logv = (sigma2.log() - c.logv_mean) / c.logv_std
            lrnr = ((b.abs().square().mean((-2, -1)) / sigma2).log() - c.lrnr_mean) / c.lrnr_std
            cols += [expand(logv), expand(lrnr)]
        return torch.stack(cols, dim=-1)

    def forward(self, z, s, b, sigma2, *, trace=False, c_override=None):
        if not torch.all(sigma2 > 0):
            raise ValueError("sigma2 must be positive")
        g = spectral_initial(z, s, b)
        gram = s @ s.mH
        eye = torch.eye(s.shape[1], dtype=s.dtype, device=s.device).expand(s.shape[0], -1, -1)
        noise_proxy = sigma2 * torch.linalg.solve(gram, eye).diagonal(dim1=-2, dim2=-1).real.sum(-1) / s.shape[1]
        shrink = smooth_shrink if self.config.shrink_p == 2 else smooth_shrink_p4
        rels, feats = [], []
        for t in range(self.config.stages):
            gamma = 2 * torch.sigmoid(self.steps[t])
            mu = g @ s + b
            qfield = posterior_field(z, mu, sigma2)
            dc = g + gamma * (right_solve((qfield - b) @ s.mH, gram) - g)
            h = hankel(dc.mT)
            f = self.features(t, z, s, b, sigma2, dc, h, noise_proxy)
            raw = self.net(f)
            relative_tau = .001 + torch.nn.functional.softplus(raw[..., 0])
            if c_override is not None:
                relative_tau = c_override[t] if c_override.ndim == 3 else c_override
            beta = torch.sigmoid(raw[..., 1])
            hs, _ = shrink(h, relative_tau)
            structured = unhankel(hs).mT
            g = dc + beta[:, None, :] * (structured - dc)
            if trace:
                rels.append(relative_tau.detach())
                feats.append(f.detach())
        if trace:
            return g, torch.stack(rels), torch.stack(feats)
        return g


def load_original_into_copy(state_dict, dtype=torch.float64):
    model = FixedHankelEstimator(FixConfig()).to(dtype=dtype)
    model.load_state_dict(state_dict)
    return model.eval()
