"""Small diagnostic: a single-pass-through receiver with randomized low-rank Hankel filtering.
Two predeclared ranks, four oversampling columns, one power step, and the same
Gaussian sketch throughout each geometry. The residual tail energy supplies a
flat proxy for the discarded values in the controller's three spectral features.
"""
import checks as c
import copy
from contextlib import ExitStack
from unittest.mock import patch
import torch
import numpy as np
import time, json

class Sketch:
    def __init__(self,n,r):
        self.n, self.r = n, r
        q=n//2
        generator=torch.Generator().manual_seed(2026112416)
        self.omega=torch.randn(q,min(q,r+4),dtype=torch.complex128,generator=generator)
    def spectrum(self,h):
        Q=torch.linalg.qr(h@self.omega,mode='reduced').Q
        Q=torch.linalg.qr(h@(h.mH@Q),mode='reduced').Q
        u,s,vh=torch.linalg.svd(Q.mH@h,full_matrices=False)
        r=self.r
        s=s[...,:r]
        self.factors=(Q@u[...,:,:r],s,vh[...,:r,:])
        power=h.abs().square().sum((-2,-1))
        q=h.shape[-1]
        self.scale=(power/q).clamp_min(1e-24).sqrt()
        if r==q:
            return s
        remainder=((power-s.square().sum(-1)).clamp_min(0)/(q-r)).sqrt()
        return torch.cat((s,remainder[...,None].expand(*s.shape[:-1],q-r)), -1)
    def shrink(self,h,relative):
        u,s,vh=self.factors
        tau=self.scale*relative
        w=s*s.square()/(s.square()+tau[...,None].square())
        return (u*w[...,None,:])@vh,tau

def install(stack,n,r):
    # Replace only references inside the controller module. The PyTorch library is untouched.
    sketch=Sketch(n,r)
    class Proxy:
        def __init__(self,target):
            self.target=target
        def __getattr__(self,name):
            return getattr(self.target,name)
    proxy=Proxy(torch)
    proxy.linalg=Proxy(torch.linalg)
    proxy.linalg.svdvals=sketch.spectrum
    stack.enter_context(patch.object(c.model_module,'torch',proxy))
    stack.enter_context(patch.object(c.model_module,'smooth_shrink',sketch.shrink))

def test():
    # A full-rank sketch must agree with the unmodified receiver.
    o=c.observed(c.bank(2026112417,2,[5],32,3),5)
    whole=c.MODELS[0](*o.args())
    with ExitStack() as stack:
        install(stack,32,16)
        check=c.MODELS[0](*o.args())
    np.testing.assert_allclose(whole.numpy(),check.numpy(),rtol=1e-8,atol=1e-9)
    results=[]
    for k in (3,8):
        n=128
        b=c.bank(2026112413,32,[5],n,k)
        o=c.observed(b,5)
        truth=b['g']; power=np.sum(abs(truth)**2,axis=(-2,-1))
        cases=[o.batch(slice(i,i+1)).args() for i in range(12)]
        jobs=[(r,m,i) for r in (0,8,16) for m in range(3) for i in range(12)]
        np.random.default_rng(2026112414).shuffle(jobs)
        times={r:[] for r in (0,8,16)}
        errors={}
        for r in times:
            with ExitStack() as stack:
                if r:
                    install(stack,n,r)
                errors[r]=np.stack([np.concatenate([c.sqerr(m(*o.batch(slice(i,i+4)).args()),truth[i:i+4])
                                for i in range(0,len(o),4)]) for m in c.MODELS])
                for m in c.MODELS:
                    m(*cases[0])
        # Interleave all methods for latency; only inference is inside each timed call.
        for r,m,i in jobs:
            with ExitStack() as stack:
                if r:
                    install(stack,n,r)
                start=time.perf_counter_ns()
                c.MODELS[m](*cases[i])
                times[r].append((time.perf_counter_ns()-start)/1e6)
        np.savez_compressed(c.OUT/f'randomized_N{n}_K{k}.npz',channel_power=power,jobs=jobs,
                    **{f'err_{r}':es for r,es in errors.items()},**{f'ms_{r}':ts for r,ts in times.items()})
        exact=np.load(c.OUT/f'scale_N{n}_K{k}.npz')['squared_error']
        np.testing.assert_allclose(errors[0],exact,rtol=1e-12,atol=1e-12)
        for r in times:
            row=dict(N=n,K=k,rank=r,nmse=(10*np.log10(errors[r].sum(-1)/power.sum())).mean(),
                     median_ms=np.median(times[r]),p90_ms=np.percentile(times[r],90))
            print(row,flush=True); results.append(row)
    return dict(full_rank_max_error=(whole-check).abs().max().item(),scaling=results)

def calibration():
    b=c.bank(2026112412,48,c.SNRS)
    base=c.observed(b,5)
    z,s,B,v=base.args()
    end=torch.linspace(0,1,30,dtype=torch.float64)
    degrees=np.pi/180
    inputs={'correct':(B,v),'amplitude x0.9':(.9*B,v),'amplitude x1.1':(1.1*B,v),
            'common phase -10 deg':(B*np.exp(-10j*degrees),v),'common phase +10 deg':(B*np.exp(10j*degrees),v),
            'phase ramp 0 to -10 deg':(B*torch.exp(-10j*degrees*end),v),'phase ramp 0 to +10 deg':(B*torch.exp(10j*degrees*end),v),
            'variance -6 dB':(B,v*10**(-.6)),'variance +6 dB':(B,v*10**.6)}
    power=np.sum(abs(b['g'])**2,axis=(-2,-1))
    errors={mode:np.stack([c.sqerr(m(z,s,supplied_b,supplied_v),b['g']) for m in c.MODELS]) for mode,(supplied_b,supplied_v) in inputs.items()}
    np.savez_compressed(c.OUT/'calibration_errors.npz',channel_power=power,**errors)
    scores={mode:float((10*np.log10(e.sum(-1)/power.sum())).mean()) for mode,e in errors.items()}
    orig=json.loads((c.OUT/'feature_results.json').read_text())['features']['original']['by_snr'][c.SNRS.index(5)]
    assert abs(scores['correct']-orig)<1e-10
    return scores

if __name__=='__main__':
    with torch.inference_mode():
        output=dict(calibration=calibration(),randomized=test())
        (c.OUT/'extra_results.json').write_text(json.dumps(output,indent=2))
