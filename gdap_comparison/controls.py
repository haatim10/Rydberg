"""Matched observation-only rank selection and exact-Rician controls.

All arrays use float64/complex128. Rank is shared across users within a
received block, but each block and each estimator selects its own rank.
The same trailing 30% pilot holdout and Rician predictive score are used
for every primary hard-rank estimator. No channel truth is accepted.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.special import i0e

from codex_verification.solver import project, ratio


def _inputs(z, s, b, var):
    z = np.asarray(z, dtype=np.float64)
    s = np.asarray(s, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    if z.ndim != 3 or s.ndim != 3 or b.shape != z.shape:
        raise ValueError('Expected z,b=(batch,N,P), s=(batch,K,P)')
    if s.shape[0] != z.shape[0] or s.shape[-1] != z.shape[-1]:
        raise ValueError('Incompatible batch or pilot dimensions')
    var = np.broadcast_to(np.asarray(var, dtype=float).reshape(-1), (len(z),)).copy()
    if np.any(var <= 0) or np.any(z < 0):
        raise ValueError('Positive variance and nonnegative magnitudes required')
    if not all(np.isfinite(x).all() for x in (z, s, b, var)):
        raise ValueError('Inputs must be finite')
    return z, s, b, var


def spectral_initial(z, s, b):
    """Batched version of canonical reference-anchored Cui initialization.

This is the same magnitude-weighted spectral matrix, magnitude-LS scale
and last-coordinate phase anchor as spectral_initialize_channel_rows.
The caller is responsible for supplying fitting columns only.
"""
    batch, n, p = z.shape
    k = s.shape[1]
    mb = np.concatenate((np.broadcast_to(s[:, None], (batch, n, k, p)),
                         b[:, :, None, :]), axis=2)
    mh = mb.conj().swapaxes(-2, -1)
    mat = (mb * z[:, :, None, :]) @ mh
    mat = 0.5 * (mat + mat.conj().swapaxes(-2, -1))
    v = np.linalg.eigh(mat)[1][..., -1]
    projected = np.abs((mh @ v[..., None])[..., 0])
    scale = np.sum(projected * z, axis=-1) / np.maximum(
        np.sum(projected ** 2, axis=-1), 1e-300)
    anchored = v * np.exp(-1j * np.angle(v[..., -1]))[..., None]
    return (scale[..., None] * anchored[..., :k]).conj()


def heldout_scores(z, s, b, var, g):
    amplitude = np.abs(g @ s + b)
    residual2 = (z - amplitude) ** 2
    kappa = 2 * z * amplitude / var[:, None, None]
    rician = residual2 / var[:, None, None] - np.log(i0e(kappa))
    return rician.mean(axis=(-2, -1)), residual2.mean(axis=(-2, -1))


def fit_rician(z, s, b, var, g0, ranks, *, steps=100, sweeps=1, snapshots=()):
    """Exact Rician pseudo-field followed by pilot LS and Hankel sweeps."""
    g = np.asarray(g0, dtype=np.complex128).copy()
    sh = s.conj().swapaxes(-2, -1)
    gram = s @ sh
    op = np.linalg.solve(gram.swapaxes(-2, -1), sh.swapaxes(-2, -1)).swapaxes(-2, -1)
    requested = set(map(int, snapshots)) | {int(steps)}
    if any(t < 0 or t > steps for t in requested):
        raise ValueError('Snapshots must lie within fitted iteration budget')
    saved = {0: g.copy()} if 0 in requested else {}
    for iteration in range(1, int(steps) + 1):
        mu = g @ s + b
        magnitude = np.abs(mu)
        phase = np.divide(mu, magnitude, out=np.zeros_like(mu), where=magnitude > 0)
        posterior = z * phase * ratio(2 * z * magnitude / var[:, None, None])
        g = (posterior - b) @ op
        if sweeps:
            g = project(g, ranks, sweeps=sweeps)
        if iteration in requested:
            saved[iteration] = g.copy()
    if not np.isfinite(g).all():
        raise FloatingPointError('Nonfinite exact-Rician estimate')
    batch = len(g)
    return g, dict(snapshots=saved, iterations=np.full(batch, int(steps), dtype=int),
                   objective_evaluations=np.zeros(batch, dtype=int),
                   line_search_failures=np.zeros(batch, dtype=int))


def _fit(method, z, s, b, var, g0, ranks, steps, snapshots=()):
    if method in ('gdap', 'fast_gdap'):
        from .algorithms import fit_gdap
        return fit_gdap(z, s, b, g0, ranks, steps=int(steps),
                        fast=method == 'fast_gdap', snapshots=snapshots)
    if method in ('hs1', 'hs4', 'em'):
        return fit_rician(z, s, b, var, g0, ranks, steps=int(steps),
                          sweeps={'hs1': 1, 'hs4': 4, 'em': 0}[method],
                          snapshots=snapshots)
    raise ValueError(f'Unknown matched comparator: {method}')


def select_rank(z, s, b, var, method, *, selection_steps=25, selection='rician'):
    """Fit all ranks on fitting pilots and score only withheld pilots."""
    z, s, b, var = _inputs(z, s, b, var)
    batch, n, p = z.shape
    cap = (n + 1) // 2
    nv = max(1, int(round(0.3 * p)))
    split = p - nv
    if split < s.shape[1]:
        raise ValueError('Fitting pilot subset cannot have full row rank')
    if selection not in ('rician', 'amplitude'):
        raise ValueError('Selection must be rician or amplitude')
    zf, sf, bf = z[..., :split], s[..., :split], b[..., :split]
    zv, sv, bv = z[..., split:], s[..., split:], b[..., split:]
    g0 = spectral_initial(zf, sf, bf)
    scores = np.empty((batch, cap), dtype=float)
    amplitude_scores = np.empty_like(scores)
    evaluations = np.zeros(batch, dtype=int)
    failures = np.zeros(batch, dtype=int)
    updates = np.zeros(batch, dtype=int)
    for rank in range(1, cap + 1):
        fitted, info = _fit(method, zf, sf, bf, var, g0,
                            np.full(batch, rank), int(selection_steps))
        scores[:, rank - 1], amplitude_scores[:, rank - 1] = heldout_scores(
            zv, sv, bv, var, fitted)
        evaluations += np.broadcast_to(info['objective_evaluations'], (batch,))
        failures += np.broadcast_to(info['line_search_failures'], (batch,))
        updates += np.broadcast_to(info['iterations'], (batch,))
    if not np.isfinite(scores).all() or not np.isfinite(amplitude_scores).all():
        raise FloatingPointError('Nonfinite heldout rank score')
    # np.argmin chooses the smaller rank at an exact tie, consistently.
    rician_rank = 1 + np.argmin(scores, axis=1)
    amplitude_rank = 1 + np.argmin(amplitude_scores, axis=1)
    chosen = rician_rank if selection == 'rician' else amplitude_rank
    diagnostics = dict(rank=chosen, rician_rank=rician_rank, amp_rank=amplitude_rank,
                       scores=scores, amplitude_scores=amplitude_scores,
                       fit_columns=np.arange(split), validation_columns=np.arange(split, p),
                       selection=selection, selection_steps=int(selection_steps),
                       selection_iterations_per_world=updates,
                       selection_objective_evaluations=evaluations,
                       selection_line_search_failures=failures)
    return chosen, diagnostics


def estimate(z, s, b, var, method, selection_steps=25, final_steps=100,
             snapshots=(), selection='rician'):
    """Return primary-budget estimate and longer-budget snapshots.

For final_steps=100,snapshots=(200,), fit once through 200 updates and
return the estimate at update 100. diag['snapshots'][200] holds the longer
fit with the same selected rank. All fits restart on all available pilots.
"""
    started = time.perf_counter()
    z, s, b, var = _inputs(z, s, b, var)
    batch, n, _ = z.shape
    if final_steps < 0 or selection_steps < 0:
        raise ValueError('Iteration budgets must be nonnegative')
    if method == 'em':
        ranks = np.full(batch, (n + 1) // 2, dtype=int)
        info = dict(rank=ranks, rician_rank=ranks, amp_rank=ranks,
                    scores=np.empty((batch, 0)), amplitude_scores=np.empty((batch, 0)),
                    fit_columns=np.arange(z.shape[-1]), validation_columns=np.array([], dtype=int),
                    selection='none', selection_steps=0,
                    selection_iterations_per_world=np.zeros(batch, dtype=int),
                    selection_objective_evaluations=np.zeros(batch, dtype=int),
                    selection_line_search_failures=np.zeros(batch, dtype=int))
    else:
        ranks, info = select_rank(z, s, b, var, method,
                                  selection_steps=selection_steps, selection=selection)
    selected = time.perf_counter()
    g0 = spectral_initial(z, s, b)
    requested = set(map(int, snapshots)) | {int(final_steps)}
    steps = max(requested)
    _, fit_info = _fit(method, z, s, b, var, g0, ranks, steps,
                       snapshots=tuple(sorted(requested)))
    primary = fit_info['snapshots'][int(final_steps)].copy()
    finished = time.perf_counter()
    info.update(method=method, final_steps=int(final_steps), computed_steps=steps,
                snapshots=fit_info['snapshots'], iterations=fit_info['iterations'],
                objective_evaluations=info['selection_objective_evaluations'] + fit_info['objective_evaluations'],
                line_search_failures=info['selection_line_search_failures'] + fit_info['line_search_failures'],
                total_update_count=info['selection_iterations_per_world'] + fit_info['iterations'],
                selection_seconds=selected - started, refit_seconds=finished - selected,
                total_seconds=finished - started)
    return primary, info
