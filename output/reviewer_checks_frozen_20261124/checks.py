"""Paired frozen-receiver diagnostics. The independent calibration bank supplies only controller constants."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import json
import platform
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1] / 'tmp/Rydberg_gdap'
sys.path.insert(0, str(REPO))
os.chdir(REPO)
from sahure import model as model_module
from sahure.train import load_model
from tcom_incumbent_guard_20261019.risk_data import make_anchor, observed
from tcom_start_ablation_20261020.starts import adaptive_path

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEEDS = [9101, 9102, 9103]
SNRS = [-10, -5, 0, 5, 10, 15, 20]
FEATURES = ['effective rank', 'largest singular-value share', 'tail singular-value share',
            'amplitude residual', 'noise-to-channel proxy', 'pilot-to-user ratio', 'Hankel size', 'stage index']
ARMS = ['original', *FEATURES, 'fix relative tau schedule', 'fix beta schedule', 'fix both schedules', 'zero start']
MODELS = [load_model(adaptive_path(seed))[0] for seed in SEEDS]


def bank(seed, count, snrs, n=32, k=3, truth=True):
    return make_anchor(seed, range(count), None, 12., snrs=snrs, N=n, K=k, heldout_count=1, truth=truth)


def constants(model, calibration):
    features, stages = [], []
    def collect(net, inputs, raw):
        features.append(inputs[0].mean((0, 1)))
        stages.append(raw.mean((0, 1)))
    with model.net.register_forward_hook(collect):
        for snr in SNRS:
            model(*observed(calibration, snr).args())
    return torch.stack(features).mean(0), torch.stack(stages).reshape(len(SNRS), 10, 2).mean(0)


def run_arm(model, obs, arm, defaults):
    feat, stage_logits = defaults
    with ExitStack() as stack:
        if arm in FEATURES:
            idx = FEATURES.index(arm)
            def replace_input(module, inputs):
                value = inputs[0].clone()
                value[..., idx] = feat[idx]
                return (value,)
            stack.enter_context(model.net.register_forward_pre_hook(replace_input))
        elif arm.startswith('fix'):
            t = 0
            heads = [0, 1] if arm.startswith('fix both') else [int(arm.startswith('fix beta'))]
            def replace_outputs(module, inputs, raw):
                nonlocal t
                value = raw.clone()
                for head in heads:
                    value[..., head] = stage_logits[t, head]
                t += 1
                return value
            stack.enter_context(model.net.register_forward_hook(replace_outputs))
        elif arm == 'zero start':
            def zero(z, s, b):
                return s.new_zeros((len(z), z.shape[1], s.shape[1]))
            stack.enter_context(patch.object(model_module, 'spectral_initial', zero))
        return model(*obs.args())


def sqerr(g, truth):
    return np.sum(np.abs(g.numpy() - truth)**2, axis=(-2, -1))


def feature_check():
    calibration = bank(2026112411, 32, SNRS, truth=False)
    test = bank(2026112412, 48, SNRS)
    truth = test['g']
    power = np.sum(abs(truth)**2, axis=(-2, -1))
    errors = np.empty((len(ARMS), len(MODELS), len(SNRS), len(truth)))
    for m, model in enumerate(MODELS):
        defaults = constants(model, calibration)
        for j, snr in enumerate(SNRS):
            obs = observed(test, snr)
            for a, arm in enumerate(ARMS):
                errors[a,m,j] = sqerr(run_arm(model, obs, arm, defaults), truth)
        print('Completed feature and initialization comparisons for fit', SEEDS[m], flush=True)
    assert np.isfinite(errors).all()
    for i in (FEATURES.index('pilot-to-user ratio')+1, FEATURES.index('Hankel size')+1):
        np.testing.assert_allclose(errors[i], errors[0], rtol=1e-9, atol=1e-11)
    np.savez_compressed(OUT/'feature_errors.npz', arms=ARMS, snrs=SNRS, seeds=SEEDS,
                        squared_error=errors, channel_power=power)
    def score(idx):
        return (10*np.log10(errors[...,idx].sum(-1) / power[idx].sum())).mean((1,2))
    nmse = score(np.arange(len(truth)))
    nmse_by_snr = (10*np.log10(errors.sum(-1)/power.sum())).mean(1)
    rng = np.random.default_rng(2026112415)
    deltas = np.stack([score(rng.integers(len(truth), size=len(truth))) for _ in range(1500)])
    lohi = np.percentile(deltas-deltas[:,0,None], [2.5,97.5], axis=0)
    return {arm:dict(nmse=float(nmse[i]), delta=float(nmse[i]-nmse[0]),
                     interval=lohi[:,i].tolist(), by_snr=nmse_by_snr[i].tolist())
            for i,arm in enumerate(ARMS)}


def scale_check():
    result = []
    for n in (32, 64, 128):
        for k in (3, 8):
            test = bank(2026112413, 32, [5], n, k)
            obs = observed(test, 5)
            truth = test['g']
            power = np.sum(abs(truth)**2, axis=(-2,-1))
            errors = np.stack([np.concatenate([sqerr(model(*obs.batch(slice(i,i+4)).args()), truth[i:i+4])
                                               for i in range(0,len(obs),4)]) for model in MODELS])
            rng = np.random.default_rng(2026112414)
            jobs = [(m,i) for m in range(3) for i in range(12) for _ in range(2)]
            rng.shuffle(jobs)
            cases = [obs.batch(slice(i,i+1)).args() for i in range(12)]
            for model in MODELS:
                for _ in range(2):
                    model(*cases[0])
            ms = []
            for m,i in jobs:
                start = time.perf_counter_ns()
                MODELS[m](*cases[i])
                ms.append((time.perf_counter_ns()-start)/1e6)
            assert np.isfinite(errors).all()
            np.savez_compressed(OUT/f'scale_N{n}_K{k}.npz', squared_error=errors, channel_power=power,
                                time_ms=ms, timing_jobs=jobs)
            row = dict(N=n,K=k, nmse=float((10*np.log10(errors.sum(-1)/power.sum())).mean()),
                       median_ms=float(np.median(ms)), p90_ms=float(np.percentile(ms,90)))
            result.append(row)
            print('Completed scaling cell', row, flush=True)
    return result


if __name__ == '__main__':
    with torch.inference_mode():
        result = dict(description='Single CPU thread, PyTorch float64/complex128, three independent frozen fits; scores are means of per-setting and per-fit ratio-of-sums NMSE in dB.',
                      platform=platform.platform(), torch_version=torch.__version__, snrs=SNRS,
                      checkpoint_sha256={seed:hashlib.sha256(adaptive_path(seed).read_bytes()).hexdigest() for seed in SEEDS})
        result['features'] = feature_check()
        (OUT/'feature_results.json').write_text(json.dumps(result,indent=2))
        result['scaling'] = scale_check()
        (OUT/'results.json').write_text(json.dumps(result,indent=2))
