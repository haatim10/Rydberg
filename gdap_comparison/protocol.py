"""Frozen, observation-matched extension of the October 21 receiver benchmark.

This campaign never writes into any archived experiment directory.  It replays
the original physical cases to support a direct baseline extension; it is not a
new independent confirmation of the previously developed receiver.
"""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import platform
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'results/gdap_comparison_20261102'
ARCHIVE = ROOT / 'results/tcom_reliability_20261021'
SEEDS = (9101, 9102, 9103)
REPLAY_METHODS = tuple(f'{f}_{s}' for f in ('receiver', 'adaptive') for s in SEEDS) + ('em100', 'compact_sparse')
CONTROL_METHODS = ('gdap', 'fast_gdap', 'hs1', 'hs4')
GROUPS = {f'{family}_mean': [f'{family}_{seed}' for seed in SEEDS] for family in ('receiver', 'adaptive')}
LABELS = {'gdap': 'Affine GDAP', 'fast_gdap': 'Affine Fast GDAP',
          'hs1': 'Rician EM + hard Hankel (1 sweep)', 'hs4': 'HS-GS (4 sweeps)',
          'receiver_mean': 'Proposed complete receiver', 'adaptive_mean': 'Adaptive learned core',
          'em100': 'EM-GS (100 steps)', 'compact_sparse': 'Sparse + EM'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {'real': jsonable(value.real), 'imag': jsonable(value.imag)}
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
        json.dump(jsonable(value), stream, indent=2, allow_nan=False)
        stream.write('\n')
        temporary = stream.name
    os.replace(temporary, path)


def save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def verify_archive():
    original = json.loads((ARCHIVE / 'protocol.json').read_text())
    policy = json.loads((ARCHIVE / 'policy.json').read_text())
    failures = []
    for category in ('source_hashes', 'checkpoint_hashes'):
        for name, digest in original[category].items():
            path = ROOT / name
            if not path.exists() or sha(path) != digest:
                failures.append(name)
    if failures:
        raise RuntimeError(f'Frozen archive verification failed: {failures}')
    if policy['protocol_sha256'] != sha(ARCHIVE / 'protocol.json'):
        raise RuntimeError('Policy does not match the archived protocol')
    for name, digest in policy['selection_evidence'].items():
        if sha(ARCHIVE / name) != digest:
            raise RuntimeError(f'Selection evidence hash mismatch: {name}')
    return original, policy


def freeze_or_verify(out, *, count=128, selection_steps=25, final_steps=100, snapshots=()):
    """Freeze before observations; concurrent reference workers share one lock."""
    import scipy
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    original, _ = verify_archive()
    spec = dict(
        name='Affine GDAP and Fast GDAP matched receiver comparison', version=1,
        archive_commit='25a4af4112e15e17684d97137e12dc9f77a84518',
        authors_code_commit='6b3ace912331eefcfdebd207179adb5a3f67c7b7',
        N=32, K=3, P=30, count=int(count),
        snrs=original['snrs'], rsrs=original['rsrs'], regimes=original['regimes'],
        test_seed=2026102104, data_seed=2026102105, timing_seed=2026110206,
        bootstrap_seed=2026110208, bootstrap_replicates=20000,
        primary_contrasts={'hs1_vs_gdap': ['gdap', 'hs1'],
                           'receiver_vs_gdap': ['gdap', 'receiver_mean']},
        primary_inference='Four whole-grid outcomes: HS1 versus GDAP and complete receiver versus GDAP, each NMSE and BER. Bonferroni98.75% paired intervals. All other contrasts/regions use descriptive pointwise95% intervals.',
        seeds=list(SEEDS), replay_methods=list(REPLAY_METHODS), control_methods=list(CONTROL_METHODS),
        groups=GROUPS, labels=LABELS, selection_steps=int(selection_steps),
        final_steps=int(final_steps), snapshots=sorted(set(map(int, snapshots))),
        primary_selection='Held-out Rician NLL; each hard-rank method selects its own shared user rank1..16 from the same first21/last9 pilot split, then spectral restart and refit on all30.',
        diagnostic_selection='Held-out amplitude-error winner is recorded without inspecting channel truth.',
        initializer='Existing common reference-aware spectral initializer; fitting-only for candidate search, all30 for final refit.',
        algorithm='GDAP retains amplitude-gradient, unprojected backtracking and one Hankel sweep; FastGDAP adds previous-factor tangent projection. Reference included inside magnitude; per-user spatial Hankel lifts.',
        step_scale='Normalized amplitude objective with initial step NP/||S||_2^2 and factor1/2 backtracking; fixed iteration budgets, no truth-based stopping.',
        precision='NumPy/SciPy complex128 and float64; frozen neural evaluation float64; one CPU thread for inference timing.',
        interpretation='Paired extension on deterministic replay of the published test bank; not a fresh independent confirmation. No retraining or test-driven rank-policy/step tuning.',
        metrics='Raw squared complex-channel error with no phase alignment. Per-cell ratio-of-sums NMSE; neural fits average scores, never channel estimates. Bootstrap physical anchors within nine regime/reference groups, shared across SNR/method.',
        ber='Same64 joint QPSK vectors and exact Rician detector; same independent data-noise realizations for all methods;384bits/anchor.',
        timing='Complete single-observation calls including rank search, initialization, validation and refit; model loading/data generation/BER excluded. Two windows, three independent timing anchors per condition per window, both after all accuracy/BER workers are idle; no historical wall times mixed into this campaign.',
        archived_protocol_sha256=sha(ARCHIVE / 'protocol.json'),
        archived_policy_sha256=sha(ARCHIVE / 'policy.json'),
        archived_summary_sha256=sha(ARCHIVE / 'nmse_summary.json'),
        source_hashes=original['source_hashes'], checkpoint_hashes=original['checkpoint_hashes'],
        implementation_hashes={f'gdap_comparison/{name}.py': sha(ROOT / 'gdap_comparison' / f'{name}.py')
                               for name in ('algorithms', 'controls', 'protocol', 'run')},
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__, platform=platform.platform()),
    )
    path = out / 'protocol.json'
    with (out / 'protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            existing = json.loads(path.read_text())
            compare = dict(existing)
            compare.pop('frozen_unix', None)
            if compare != spec:
                differing = [k for k in spec if spec[k] != compare.get(k)]
                raise RuntimeError(f'Frozen comparison configuration changed: {differing}; use a distinct output directory')
        else:
            write_json(path, dict(**spec, frozen_unix=time.time()))
    return spec, sha(path)
