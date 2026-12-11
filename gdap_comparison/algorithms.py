"""GDAP/FastGDAP adapted to noisy affine multiuser observations.

Reference: Zhang, Chen and Wei, ISIT 2025, Algorithms 1--2. The reference
implementation inspected is Aragornll-Zhang/spec_sparse_pr at commit
6b3ace912331eefcfdebd207179adb5a3f67c7b7 (algorithms/GDAP.m,
Fast_GDAP.m and get_grad_pr.m).

The amplitude objective and unprojected backtracking test are retained. The
forward operator is G -> G S + B, and Hankel processing is applied to each
user's antenna sequence. Because this sensing operator has a different scale
from dense Gaussian sensing, the initial step is NP / ||S||_2**2. A finite
iteration budget replaces noiseless/phase-aligned stopping. These are explicit
adaptations, not a claim to have executed or reproduced the MATLAB experiments.

FastGDAP retains factors of the pre-antidiagonal-averaging rank-r matrix.
For 2r <= min(H.shape), it uses QR and a 2r core SVD. For larger ranks (or a
numerically degenerate QR basis), it computes the identical tangent projection
explicitly and uses a full SVD. Full Hankel rank is an exact structural bypass.
"""
from functools import lru_cache

import numpy as np


SOURCE_COMMIT = "6b3ace912331eefcfdebd207179adb5a3f67c7b7"
MAX_HALVINGS = 30


def sign_complex(value):
    """MATLAB complex sign, including sign(0) = 0."""
    value = np.asarray(value, dtype=np.complex128)
    magnitude = np.abs(value)
    return np.divide(value, magnitude, out=np.zeros_like(value), where=magnitude > 0)


def amplitude_objective(z, s, b, g):
    """Return per-block 1/(2NP) || |GS+B| - Z ||_F^2."""
    return 0.5 * np.mean((np.abs(g @ s + b) - z) ** 2, axis=(-2, -1))


def amplitude_objective_gradient(z, s, b, g):
    """Real-inner-product gradient: df = Re <gradient, direction>."""
    field = g @ s + b
    measurement_count = z.shape[-2] * z.shape[-1]
    residual = field - z * sign_complex(field)
    gradient = residual @ np.swapaxes(s.conj(), -2, -1) / measurement_count
    objective = 0.5 * np.mean((np.abs(field) - z) ** 2, axis=(-2, -1))
    return objective, gradient


@lru_cache(maxsize=None)
def _geometry(n):
    q = (n + 1) // 2
    m = n - q + 1
    indices = np.arange(m)[:, None] + np.arange(q)[None, :]
    counts = np.bincount(indices.ravel(), minlength=n)
    gather = np.full((n, int(counts.max())), indices.size, dtype=int)
    for i in range(n):
        positions = np.flatnonzero(indices.ravel() == i)
        gather[i, :len(positions)] = positions
    return indices, gather, counts


def hankel_lift(g):
    """B,N,K channel -> B,K,m,q spatial Hankel matrices."""
    indices, _, _ = _geometry(g.shape[-2])
    return np.swapaxes(g, -2, -1)[..., indices]


def hankel_average(h):
    """B,K,m,q matrices -> B,N,K, averaging every antidiagonal."""
    n = h.shape[-2] + h.shape[-1] - 1
    _, gather, counts = _geometry(n)
    flat = h.reshape(*h.shape[:-2], -1)
    flat = np.concatenate((flat, np.zeros((*flat.shape[:-1], 1), dtype=flat.dtype)), axis=-1)
    sequence = flat[..., gather].sum(axis=-1) / counts
    return np.swapaxes(sequence, -2, -1)


def _truncated_svd(h, rank):
    u, singular, vh = np.linalg.svd(h, full_matrices=False)
    u, singular, vh = u[..., :rank], singular[..., :rank], vh[..., :rank, :]
    v = np.swapaxes(vh.conj(), -2, -1)
    return (u * singular[..., None, :]) @ vh, u, v


def tangent_projection(h, u, v):
    """Orthogonal tangent-space projection at factors U,V."""
    uh = np.swapaxes(u.conj(), -2, -1)
    vh = np.swapaxes(v.conj(), -2, -1)
    left = u @ (uh @ h)
    right = (h @ v) @ vh
    return left + right - u @ ((uh @ h) @ v) @ vh


def _fast_truncation(h, u, v, rank):
    """Tangent projection plus rank truncation, using a small QR/SVD core."""
    # A 2r-column basis cannot be orthonormal when 2r exceeds a matrix side.
    if 2 * rank > min(h.shape[-2:]):
        low, unew, vnew = _truncated_svd(tangent_projection(h, u, v), rank)
        return low, unew, vnew, np.ones(h.shape[:-2], dtype=bool)
    uh = np.swapaxes(u.conj(), -2, -1)
    vh = np.swapaxes(v.conj(), -2, -1)
    uth = uh @ h
    c = uth @ v
    x = np.swapaxes((uth - c @ vh).conj(), -2, -1)
    y = h @ v - u @ c
    q1, r1 = np.linalg.qr(x, mode="reduced")
    q2, r2 = np.linalg.qr(y, mode="reduced")
    ub = np.concatenate((u, q2), axis=-1)
    vb = np.concatenate((v, q1), axis=-1)
    ident = np.eye(2 * rank)
    # Rank-deficient residuals can make QR's completion overlap old factors.
    # The explicit tangent projection remains valid in those cases.
    err_u = np.max(np.abs(np.swapaxes(ub.conj(), -2, -1) @ ub - ident), axis=(-2, -1))
    err_v = np.max(np.abs(np.swapaxes(vb.conj(), -2, -1) @ vb - ident), axis=(-2, -1))
    fallback = (err_u > 1e-8) | (err_v > 1e-8)
    core = np.zeros((*h.shape[:-2], 2 * rank, 2 * rank), dtype=np.complex128)
    core[..., :rank, :rank] = c
    core[..., :rank, rank:] = np.swapaxes(r1.conj(), -2, -1)
    core[..., rank:, :rank] = r2
    uc, singular, vhc = np.linalg.svd(core, full_matrices=False)
    unew = ub @ uc[..., :rank]
    vnew = vb @ np.swapaxes(vhc[..., :rank, :].conj(), -2, -1)
    low = (unew * singular[..., None, :rank]) @ np.swapaxes(vnew.conj(), -2, -1)
    if np.any(fallback):
        lf, uf, vf = _truncated_svd(tangent_projection(h[fallback], u[fallback], v[fallback]), rank)
        low[fallback], unew[fallback], vnew[fallback] = lf, uf, vf
    return low, unew, vnew, fallback


def project_hankel(g, ranks):
    """One hard Hankel sweep; rank is scalar or per-observation-block."""
    g = np.asarray(g, dtype=np.complex128)
    ranks = np.broadcast_to(np.asarray(ranks, dtype=int), (len(g),))
    cap = (g.shape[-2] + 1) // 2
    out = g.copy()
    active = ranks < cap
    if np.any(active):
        h = hankel_lift(g[active])
        u, singular, vh = np.linalg.svd(h, full_matrices=False)
        mask = np.arange(cap)[None, None, :] < ranks[active, None, None]
        low = (u * (singular * mask)[..., None, :]) @ vh
        out[active] = hankel_average(low)
    return out


def _inputs(z, s, b, g0, rank):
    z = np.asarray(z, dtype=np.float64)
    s, b, g = (np.asarray(x, dtype=np.complex128) for x in (s, b, g0))
    if g.ndim != 3 or z.ndim != 3 or s.ndim != 3 or b.ndim != 3:
        raise ValueError("Expected batched arrays Z/B:(batch,N,P), S:(batch,K,P), G0:(batch,N,K)")
    batch, n, k = g.shape
    if z.shape != b.shape or z.shape[:2] != (batch, n) or s.shape != (batch, k, z.shape[-1]):
        raise ValueError("Inconsistent observation, pilot, reference or initializer shapes")
    if not all(np.isfinite(x).all() for x in (z, s, b, g)) or np.any(z < 0):
        raise ValueError("Inputs must be finite and magnitudes nonnegative")
    raw_ranks = np.broadcast_to(np.asarray(rank), (batch,))
    cap = (n + 1) // 2
    if np.any(raw_ranks != np.floor(raw_ranks)) or np.any(raw_ranks < 1) or np.any(raw_ranks > cap):
        raise ValueError("Ranks must be integers between one and Hankel capacity")
    return z, s, b, g.copy(), raw_ranks.astype(int)


def fit_gdap(z, s, b, g0, rank, steps=100, fast=False, snapshots=()):
    """Run a fixed-budget affine GDAP or FastGDAP fit.

    Returns (G, diagnostics). Diagnostic arrays have one value per block;
    ``snapshots`` maps requested integer iteration counts to channel arrays.
    No channel truth, path metadata, validation values or noise variance enters
    this amplitude-fitting routine. A caller supplies initialization and ranks.
    """
    z, s, b, g, ranks = _inputs(z, s, b, g0, rank)
    if int(steps) != steps or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    steps = int(steps)
    requested = set(map(int, snapshots))
    if any(t < 0 or t > steps for t in requested):
        raise ValueError("Snapshot steps must lie within the iteration budget")
    batch, n, k = g.shape
    measurement_count = n * z.shape[-1]
    norm2 = np.linalg.svd(s, compute_uv=False)[:, 0] ** 2
    if np.any(norm2 <= 0):
        raise ValueError("Pilot operator must have positive spectral norm")
    initial_step = measurement_count / norm2
    evals = np.zeros(batch, dtype=np.int64)
    failures = np.zeros(batch, dtype=np.int64)
    halvings = np.zeros(batch, dtype=np.int64)
    min_relative_step = np.ones(batch)
    projected_increases = np.zeros(batch, dtype=np.int64)
    unprojected_violations = np.zeros(batch, dtype=np.int64)
    fallback_counts = np.zeros(batch, dtype=np.int64)
    kept = {0: g.copy()} if 0 in requested else {}
    cap = (n + 1) // 2
    factor_state = {}
    groups = [(int(r), np.flatnonzero(ranks == r)) for r in np.unique(ranks) if r < cap]
    previous_trial = None
    initial_objective = None
    for iteration in range(1, steps + 1):
        objective, gradient = amplitude_objective_gradient(z, s, b, g)
        evals += 1
        if initial_objective is None:
            initial_objective = objective.copy()
        if previous_trial is not None:
            projected_increases += objective > previous_trial
        step = initial_step.copy()
        trial = g - step[:, None, None] * gradient
        trial_objective = amplitude_objective(z, s, b, trial)
        evals += 1
        for _ in range(MAX_HALVINGS):
            bad = (~np.isfinite(trial_objective)) | (trial_objective > objective)
            if not np.any(bad):
                break
            step[bad] *= 0.5
            halvings[bad] += 1
            trial[bad] = g[bad] - step[bad, None, None] * gradient[bad]
            trial_objective[bad] = amplitude_objective(z[bad], s[bad], b[bad], trial[bad])
            evals[bad] += 1
        failed = (~np.isfinite(trial_objective)) | (trial_objective > objective)
        failures += failed
        trial[failed] = g[failed]
        trial_objective[failed] = objective[failed]
        min_relative_step = np.minimum(min_relative_step, step / initial_step)
        unprojected_violations += trial_objective > objective
        previous_trial = trial_objective.copy()
        if fast:
            updated = trial.copy()
            for r, indices in groups:
                h = hankel_lift(trial[indices])
                if iteration == 1:
                    low, u, v = _truncated_svd(h, r)
                else:
                    uold, vold = factor_state[r]
                    low, u, v, fallback = _fast_truncation(h, uold, vold, r)
                    fallback_counts[indices] += fallback.sum(axis=-1)
                    # A failed search leaves both the channel and its prior
                    # pre-averaging factor state unchanged.
                    failed_group = failed[indices]
                    u[failed_group] = uold[failed_group]
                    v[failed_group] = vold[failed_group]
                factor_state[r] = (u, v)
                updated[indices] = hankel_average(low)
            updated[failed] = g[failed]
            g = updated
        else:
            updated = project_hankel(trial, ranks)
            updated[failed] = g[failed]
            g = updated
        if iteration in requested:
            kept[iteration] = g.copy()
    final_objective = amplitude_objective(z, s, b, g)
    evals += 1
    if initial_objective is None:
        initial_objective = final_objective.copy()
    if previous_trial is not None:
        projected_increases += final_objective > previous_trial
    diag = dict(
        snapshots=kept,
        objective_evaluations=evals,
        line_search_failures=failures,
        line_search_halvings=halvings,
        minimum_relative_step=min_relative_step,
        unprojected_decrease_violations=unprojected_violations,
        projected_objective_increases=projected_increases,
        tangent_full_svd_fallbacks=fallback_counts,
        iterations=np.full(batch, steps, dtype=np.int64),
        initial_objective=initial_objective,
        final_objective=final_objective,
        initial_step=initial_step,
        finite=np.isfinite(g).all(axis=(-2, -1)),
        stopping_rule="fixed_iteration_budget",
        source_commit=SOURCE_COMMIT,
    )
    return g, diag
