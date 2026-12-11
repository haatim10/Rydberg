"""Replay the archived rank check with the letter's three 30-input-pilot fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1] / 'tmp' / 'Rydberg_gdap'
sys.path.insert(0, str(REPO))
from optshrink_rank_check import run as archive
from optshrink_rank_check.estimator import select_and_estimate
from fair_optshrink.estimator import estimate, lookup_key, tensors
from sahure.train import load_model
from sahure_expansion.data import world

OLD = REPO / 'results/optshrink_rank_check'
TRAIN = REPO / 'results/tcom_pilot_em_20261018'
SEEDS = (9101, 9102, 9103)
FITS = tuple(f'learned_{seed}' for seed in SEEDS)
CONTROLS = ('opt_selected', 'rank_final', 'rank_loop', 'em100')
METHODS = FITS + CONTROLS
EM100 = dict(rank=0, strength=0., iterations=100, placement='loop')


def read_json(path):
    return json.loads(path.read_text())


def configure():
    global models, frozen
    os.chdir(REPO)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    frozen = archive.frozen_parent()
    models = {}
    training = read_json(TRAIN / 'training_summary.json')
    for row in training['checkpoints']:
        if row['arm'] != 'context30':
            continue
        path = Path(row['checkpoint'])
        assert archive.sha(path) == row['checkpoint_sha256']
        model, _ = load_model(path, dtype=torch.float64)
        assert sum(p.numel() for p in model.parameters()) == 188
        models[f"learned_{row['seed']}"] = model.eval()
    assert set(models) == set(FITS)


def protocol():
    fit_rows = [r for r in read_json(TRAIN / 'training_summary.json')['checkpoints'] if r['arm'] == 'context30']
    return dict(
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        scope='Ten-stage final adaptive core only; no bypass, postfilter, ensemble, training or retuning.',
        checkpoint_files={r['checkpoint']:r['checkpoint_sha256'] for r in fit_rows},
        archive_manifests={str(p.relative_to(REPO)):archive.sha(p) for p in
                          [OLD/'manifest.json', OLD/'frozen_selection.json', OLD/'summary.json',
                           REPO/'results/fair_optshrink/frozen_selection.json']},
        primary='First 126 conditions x 2 banks x 16 channels (4032 individual channels). Two further conditions x 32 reported separately.',
        aggregation='Within condition pool squared errors and channel energy across 32 channels, convert ratio to dB, then average equally over conditions and over fit scores. Failures use per-channel linear NMSE > 1.',
        accuracy='Regenerate observations and truth using original generator, validate both file hashes in every cell, replay archived reference implementation for all four classical methods.',
        time='Separate serial session: complete batch-one CPU calls including initialisation, model forward or rank search and refit when applicable. One warmup per method/condition and three randomly interleaved timed calls per condition and fit. Same seeded archived timing worlds, primary conditions only. No I/O or model loading in timer.',
        runtime=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),machine=platform.machine(),threads=1),
        methods=list(METHODS))


@torch.inference_mode()
def evaluate_one(task):
    bank,j = task
    spec = archive.SPECS[j]
    result = OUT / 'cells' / f"bank{bank}_{spec['id']}.npz"
    if result.exists():
        return task
    original_manifest=read_json(OLD/'data'/f'bank{bank}'/spec['id']/'manifest.json')
    assert original_manifest['selection_sha256'] == archive.sha(OLD/'frozen_selection.json')
    # Recreate only a temporary copy of this cell; never write to the archive.
    with tempfile.TemporaryDirectory() as temp:
        archive.ROOT = Path(temp)
        (archive.ROOT/'frozen_selection.json').symlink_to(OLD/'frozen_selection.json')
        d = archive.data(bank,j)
        new_dir=archive.ROOT/'data'/f'bank{bank}'/spec['id']
        for name,digest in original_manifest['hashes'].items():
            assert archive.sha(new_dir/Path(name).name) == digest, (bank,j,name)
        g = archive.load(new_dir/'truth.npz')
    np.testing.assert_array_equal(g['trial_ids'],d['trial_ids'])
    obs = tensors(d)
    outputs = {name:models[name](*obs.args()).numpy() for name in FITS}
    keys = lookup_key(obs)
    assert len(set(keys)) == 1
    outputs['opt_selected'] = estimate(obs,frozen['choices'][keys[0]]['selected']).numpy()
    outputs['em100'] = estimate(obs,EM100).numpy()
    for mode in ('final','loop'):
        outputs['rank_'+mode] = np.concatenate([select_and_estimate(obs.batch(slice(i,i+1)),frozen,mode)[0].numpy()
                                                for i in range(len(obs))],axis=0)
    truth = g['g']
    error = np.stack([np.square(abs(outputs[name]-truth)).sum(axis=(-1,-2)) for name in METHODS])
    power = np.square(abs(truth)).sum(axis=(-1,-2))
    assert np.isfinite(error).all() and (power>0).all()
    archive.save(result,squared_error=error,power=power,ids=d['trial_ids'],methods=np.asarray(METHODS))
    return task


@torch.inference_mode()
def benchmark_timing():
    for j,sp in enumerate(archive.SPECS[:126]):
        dest=OUT/'timing'/f"{sp['id']}.json"
        if dest.exists():
            continue
        w,_=world(j,archive.CONFIG['timing_seed'],**sp)
        obs=tensors(dict(z=w.Z[None],s=w.S[None],b=w.B[None],sigma2=np.array([w.sigma2])))
        calls={name:(lambda name=name: models[name](*obs.args())) for name in FITS}
        calls.update(
            opt_selected=lambda:estimate(obs,frozen['choices'][lookup_key(obs)[0]]['selected']),
            rank_final=lambda:select_and_estimate(obs,frozen,'final'),
            rank_loop=lambda:select_and_estimate(obs,frozen,'loop'),
            em100=lambda:estimate(obs,EM100))
        for call in calls.values():
            call()
        durations={name:[] for name in METHODS}
        rng=np.random.default_rng(archive.CONFIG['timing_seed']+j)
        for rep in range(3):
            for name in rng.permutation(METHODS):
                start=time.perf_counter_ns()
                calls[name]()
                durations[name].append((time.perf_counter_ns()-start)/1e6)
        archive.write(dest,dict(spec=sp,ms=durations))
        if (j+1)%20==0: print(f'Timing {j+1}/126',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['accuracy','timing'])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    os.chdir(REPO)
    stamp=OUT/'protocol.json'
    if stamp.exists():
        assert read_json(stamp)==protocol(), 'Inputs or runtime changed'
    else:
        archive.write(stamp,protocol())
    if args.phase=='accuracy':
        todo=[(b,j) for b in range(2) for j in range(len(archive.SPECS))]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=configure) as pool:
            for n,_ in enumerate(pool.map(evaluate_one,todo),start=1):
                if n%16==0: print(f'Accuracy {n}/{len(todo)}',flush=True)
    else:
        configure()
        benchmark_timing()
