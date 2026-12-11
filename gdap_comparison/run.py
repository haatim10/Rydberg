"""Execute paired GDAP receiver extensions without modifying historical results."""
import os
for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .protocol import (ARCHIVE, DEFAULT_OUT, SEEDS, REPLAY_METHODS, CONTROL_METHODS,
                       freeze_or_verify, load, save, sha, write_json, verify_archive)
from tcom_reliability_20261021 import study
from tcom_reliability_20261021.ber import data_for
from tcom_followups_20261017.ber_detector import detect, hypotheses
from sahure.data import Observations


def cells(args):
    return [(regime, L, ref, snr) for regime, L in study.REGIMES for ref in study.RSRS for snr in study.SNRS
            if (args.regime is None or regime == args.regime)
            and (args.reference is None or ref == args.reference)
            and (args.snr is None or snr == args.snr)]


def label(regime, ref, snr):
    return f'{regime}_rsr{ref:g}_snr{snr:g}'


def as_observations(a):
    return Observations(*(torch.from_numpy(a[k]) for k in ('z', 's', 'b', 'sigma2')))


def observations(out, regime, L, ref, snr, count, digest):
    lock_path = out / 'locks' / f'{regime}_rsr{ref:g}.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _observations_locked(out, regime, L, ref, snr, count, digest)


def _observations_locked(out, regime, L, ref, snr, count, digest):
    path = out / 'observations' / f'{label(regime, ref, snr)}.npz'
    if path.exists():
        a = load(path)
        assert str(a['protocol_sha256']) == digest and len(a['z']) == count
        return a, path
    anchor_path = out / 'anchors' / f'{regime}_rsr{ref:g}.npz'
    if anchor_path.exists():
        anchor = load(anchor_path)
        assert str(anchor['comparison_protocol_sha256']) == digest
    else:
        anchor = study.make_anchor(study.TEST_SEED, range(count), L, ref, truth=True)
        anchor['comparison_protocol_sha256'] = np.array(digest)
        save(anchor_path, **anchor)
    obs = study.observed(anchor, snr)
    a = {k: x.numpy() for k, x in zip(('z', 's', 'b', 'sigma2'), obs.args())}
    a.update(truth_g=anchor['g'], truth_energy=np.sum(abs(anchor['g']) ** 2, axis=(-2, -1)),
             indices=anchor['indices'], local_indices=anchor['local_indices'],
             regime=np.array(regime), rsr=np.array(ref), snr=np.array(snr),
             protocol_sha256=np.array(digest), anchor_sha256=np.array(sha(anchor_path)))
    assert a['z'].shape == (count, 32, 30) and a['s'].shape == (count, 3, 30)
    save(path, **a)
    return a, path


def check_cached(path, digest, observation_path):
    if not path.exists():
        return False
    a = load(path)
    assert str(a['protocol_sha256']) == digest
    assert str(a['observation_sha256']) == sha(observation_path)
    assert np.isfinite(a['estimates']).all() and np.isfinite(a['errors']).all()
    return True


def result_arrays(estimates, names, a, observation_path, digest):
    estimates = np.asarray(estimates, dtype=np.complex128)
    if not np.isfinite(estimates).all():
        raise FloatingPointError('Nonfinite estimator output; no cases will be omitted')
    errors = np.sum(abs(estimates - a['truth_g'][None]) ** 2, axis=(-2, -1))
    return dict(estimates=estimates, errors=errors, method_names=np.array(names),
                truth_energy=a['truth_energy'], indices=a['indices'], local_indices=a['local_indices'],
                protocol_sha256=np.array(digest), observation_sha256=np.array(sha(observation_path)),
                regime=a['regime'], rsr=a['rsr'], snr=a['snr'])


def old_method(obs, name, policy, engine):
    if name.startswith('adaptive_'):
        return engine['starts'].start('adaptive', obs, seed=int(name.rsplit('_', 1)[1]))
    return study.estimate_method(obs, name, policy, engine)


@torch.no_grad()
def replay(args, out, digest):
    _, policy = verify_archive()
    engine = study.engine()
    old_rows = json.loads((ARCHIVE / 'nmse_summary.json').read_text())['cells']
    for regime, L, ref, snr in cells(args):
        name = label(regime, ref, snr)
        a, source = observations(out, regime, L, ref, snr, args.count, digest)
        destination = out / 'replay' / (name + '.npz')
        if check_cached(destination, digest, source):
            print('REPLAY cached', name, flush=True)
            continue
        obs = as_observations(a)
        start = time.perf_counter()
        predictions = np.stack([old_method(obs, method, policy, engine).numpy() for method in REPLAY_METHODS])
        arrays = result_arrays(predictions, REPLAY_METHODS, a, source, digest)
        parity = {}
        if args.count == 128:
            row = next(r for r in old_rows if r['regime'] == regime and r['rsr'] == ref and r['snr'] == snr)
            for i, method in enumerate(REPLAY_METHODS):
                if method not in row['methods']:
                    continue
                actual = float(10 * np.log10(arrays['errors'][i].sum() / a['truth_energy'].sum()))
                expected = row['methods'][method]['nmse_db']
                if not np.isclose(actual, expected, atol=1e-8, rtol=0):
                    raise AssertionError(f'Archived replay mismatch {name}/{method}: {actual} versus {expected}')
                parity[method] = dict(actual_db=actual, expected_db=expected, abs_difference_db=abs(actual-expected))
        save(destination, **arrays)
        write_json(out / 'replay' / (name + '.json'), dict(cell=name, parity=parity,
                   parity_scope='All matching methods checked against original128-anchor summary' if args.count == 128 else 'Subset smoke: no claim of matching full-bank averages',
                   batch_wall_seconds=time.perf_counter() - start, source_sha256=sha(destination)))
        print('REPLAY', name, f'{time.perf_counter()-start:.2f}s', flush=True)


def control(args, out, digest):
    from .controls import estimate
    methods = tuple(args.methods or CONTROL_METHODS)
    if not set(methods).issubset(CONTROL_METHODS):
        raise ValueError('Control methods must be members of frozen comparison methods')
    # Each method owns a file, allowing independent methods/reference workers.
    for regime, L, ref, snr in cells(args):
        name = label(regime, ref, snr)
        a, source = observations(out, regime, L, ref, snr, args.count, digest)
        for method in methods:
            destination = out / 'controls' / method / (name + '.npz')
            if check_cached(destination, digest, source):
                print('CONTROL cached', method, name, flush=True)
                continue
            start = time.perf_counter()
            g, diagnostics = estimate(a['z'], a['s'], a['b'], a['sigma2'], method,
                    selection_steps=args.selection_steps, final_steps=args.final_steps,
                    snapshots=tuple(args.snapshots), selection='rician')
            diagnostics = dict(diagnostics)
            snapshots = diagnostics.pop('snapshots', {})
            names, predictions = [method], [g]
            for steps in sorted(set(args.snapshots)):
                if steps == args.final_steps:
                    continue
                if steps not in snapshots:
                    raise RuntimeError(f'Missing requested snapshot {method}/{steps}')
                names.append(f'{method}_{steps}')
                predictions.append(snapshots[steps])
            arrays = result_arrays(predictions, names, a, source, digest)
            if 'rank' in diagnostics:
                arrays['rank'] = np.asarray(diagnostics['rank'])
            if 'amp_rank' in diagnostics:
                arrays['amplitude_selected_rank'] = np.asarray(diagnostics['amp_rank'])
            save(destination, **arrays)
            write_json(destination.with_suffix('.json'), dict(cell=name, method=method,
                       diagnostics=diagnostics, batch_wall_seconds=time.perf_counter()-start,
                       source_sha256=sha(destination)))
            print('CONTROL', method, name, f'{time.perf_counter()-start:.2f}s', flush=True)


def combined_results(out, cell, digest, source):
    files = [out/'replay'/f'{cell}.npz'] + [out/'controls'/m/f'{cell}.npz' for m in CONTROL_METHODS]
    values, names, hashes = [], [], {}
    for path in files:
        if not check_cached(path, digest, source):
            raise FileNotFoundError(path)
        a = load(path)
        values.extend(a['estimates'])
        names.extend(map(str, a['method_names']))
        hashes[str(path.relative_to(out))] = sha(path)
    if len(names) != len(set(names)):
        raise RuntimeError('Duplicate estimator names in combined results')
    return names, np.stack(values), hashes


def ber(args, out, digest):
    bits = hypotheses(3)[1]
    archived_rows = json.loads((ARCHIVE / 'ber/summary.json').read_text())['cells']
    for regime, L, ref, snr in cells(args):
        name = label(regime, ref, snr)
        a, source = observations(out, regime, L, ref, snr, args.count, digest)
        names, channels, hashes = combined_results(out, name, digest, source)
        names = ['perfect_csi'] + names
        channels = np.concatenate((a['truth_g'][None], channels))
        path = out/'ber'/f'{name}.npz'
        ledger = path.with_suffix('.json')
        if path.exists():
            previous = load(path)
            assert str(previous['protocol_sha256']) == digest
            assert json.loads(ledger.read_text())['prediction_hashes'] == hashes
            print('BER cached', name, flush=True)
            continue
        reference = a['b'][..., :1]
        data = np.stack([data_for(a['truth_g'][i], reference[i], float(a['sigma2'][i]), regime, ref, int(a['local_indices'][i]))[0]
                         for i in range(args.count)])
        errors = np.zeros((len(names), args.count, 3), dtype=np.int64)
        reused, seen = [], {}
        start = time.perf_counter()
        for mi, method in enumerate(names):
            fingerprint = hashlib.sha256(channels[mi].tobytes()).hexdigest()
            if fingerprint in seen:
                previous = seen[fingerprint]
                assert np.array_equal(channels[mi], channels[previous])
                errors[mi] = errors[previous]
                reused.append(names[previous])
                continue
            seen[fingerprint] = mi
            reused.append('')
            for i in range(args.count):
                decoded = detect(data[i], channels[mi, i], reference[i], float(a['sigma2'][i]))
                errors[mi, i] = np.count_nonzero(decoded != bits, axis=(0, 2))
        parity = {}
        if args.count == 128:
            lookup = {r['method']: r for r in archived_rows
                      if r['regime'] == regime and r['rsr_db'] == ref and r['snr_db'] == snr}
            for mi, method in enumerate(names):
                if method in lookup:
                    actual = int(errors[mi].sum())
                    expected = int(lookup[method]['bit_errors'])
                    if actual != expected:
                        raise AssertionError(f'Archived BER replay mismatch {name}/{method}: {actual} versus {expected}')
                    parity[method] = dict(actual_errors=actual, expected_errors=expected)
        save(path, method_names=np.array(names), errors_per_user=errors,
             bits_per_user=np.full((args.count, 3), 128, dtype=np.int64), duplicate_of=np.array(reused),
             indices=a['indices'], local_indices=a['local_indices'], protocol_sha256=np.array(digest),
             observation_sha256=np.array(sha(source)), regime=a['regime'], rsr=a['rsr'], snr=a['snr'])
        write_json(ledger, dict(prediction_hashes=hashes, source_sha256=sha(path),
                   data_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                   elapsed_seconds=time.perf_counter()-start, unique_detector_methods=len(seen),
                   archived_ber_parity=parity))
        print('BER', name, f'{time.perf_counter()-start:.2f}s', flush=True)


@torch.no_grad()
def timing(args, out, digest):
    from .controls import estimate
    _, policy = verify_archive()
    engine = study.engine()
    names = REPLAY_METHODS + CONTROL_METHODS
    if args.methods:
        names = tuple(args.methods)
    if not set(names).issubset(REPLAY_METHODS + CONTROL_METHODS):
        raise ValueError('Unknown timing method')
    path = out / f'timing_window{args.window}.json'
    if path.exists():
        raise RuntimeError('Timing window already exists; no repeated timing until a desired result')
    rng = np.random.default_rng(2026110206 + args.window)
    rows = []
    start_index = 500 if args.window == 1 else 600
    for regime, L, ref, snr in cells(args):
        anchor = study.make_anchor(2026110206, range(start_index, start_index+args.timing_count), L, ref,
                                   truth=False, snrs=(snr,))
        obs = study.observed(anchor, snr)
        rows.extend((dict(regime=regime, rsr=ref, snr=snr, index=start_index+i), obs.batch(slice(i,i+1)))
                    for i in range(args.timing_count))
    def call(name, obs):
        if name in CONTROL_METHODS:
            a = [x.numpy() for x in obs.args()]
            return estimate(*a, name, selection_steps=args.selection_steps,
                            final_steps=args.final_steps, snapshots=(), selection='rician')[0]
        return old_method(obs, name, policy, engine).numpy()
    # Full calls are warmed; timing never reuses estimates or selected ranks.
    warm_ids = [0]
    weak = next((i for i,(meta,_) in enumerate(rows) if meta['rsr']==5 and meta['snr']>30), None)
    if weak is not None:
        warm_ids.append(weak)
    for wi in warm_ids:
        for name in names:
            call(name, rows[wi][1])
    records = []
    tick = time.perf_counter()
    for wi in rng.permutation(len(rows)):
        metadata, obs = rows[wi]
        for mi in rng.permutation(len(names)):
            name = names[mi]
            start = time.perf_counter_ns()
            value = call(name, obs)
            milliseconds = (time.perf_counter_ns()-start)/1e6
            if not np.isfinite(value).all():
                raise FloatingPointError(f'Nonfinite timing result {metadata}/{name}')
            records.append(dict(**metadata, method=name, ms=milliseconds))
        if len(records) % (len(names)*10) == 0:
            print('TIMING',len(records),'/',len(rows)*len(names),flush=True)
    write_json(path, dict(protocol_sha256=digest, window=args.window, methods=names,
               complete_calls=True, batch_size=1, cpu_threads=1,
               timing_count_per_cell=args.timing_count, records=records,
               elapsed_seconds=time.perf_counter()-tick,
               excluded=['model loading','observation generation','BER decoding'],
               includes=['initialization','rank candidates','validation','restart','refit','line search','structural processing','receiver recovery']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['freeze','replay','control','ber','timing'], required=True)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--reference', type=float, choices=study.RSRS)
    parser.add_argument('--regime', choices=[r for r,_ in study.REGIMES])
    parser.add_argument('--snr', type=float, choices=study.SNRS)
    parser.add_argument('--count', type=int, default=128)
    parser.add_argument('--selection-steps', type=int, default=25)
    parser.add_argument('--final-steps', type=int, default=100)
    parser.add_argument('--snapshots', type=int, nargs='*', default=[])
    parser.add_argument('--methods', nargs='*')
    parser.add_argument('--window', type=int, choices=[1,2], default=1)
    parser.add_argument('--timing-count', type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or args.count > 128 or args.selection_steps < 1 or args.final_steps < 1:
        parser.error('Invalid frozen observation/iteration budget')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, digest = freeze_or_verify(args.output, count=args.count, selection_steps=args.selection_steps,
                                 final_steps=args.final_steps, snapshots=args.snapshots)
    if args.stage == 'freeze':
        print('FROZEN',args.output/'protocol.json',digest,flush=True)
        return
    globals()[args.stage](args,args.output,digest)


if __name__ == '__main__':
    main()
