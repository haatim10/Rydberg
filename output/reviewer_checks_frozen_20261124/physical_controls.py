"""Direct interventions on the physical threshold in the units of the Hankel singular values."""
import checks as c
import json
from unittest.mock import patch
from contextlib import nullcontext
import numpy as np
import torch

def run():
    dev=c.bank(2026112411,32,c.SNRS,truth=False)
    test=c.bank(2026112412,48,c.SNRS)
    truth=test['g']; power=(abs(truth)**2).sum((-2,-1))
    frozen=[]
    for model in c.MODELS:
        all_tau=[]
        for snr in c.SNRS:
            _,trace=model(*c.observed(dev,snr).args(),diagnostics=True)
            all_tau.append(torch.stack([row['tau'].mean() for row in trace]))
        taus=torch.stack(all_tau).mean(0)
        per_snr=[]
        for snr in c.SNRS:
            original=c.model_module.smooth_shrink
            stages=iter(taus)
            def fixed_tau(h,rel):
                scale=(h.abs().square().sum((-2,-1))/min(h.shape[-2:])).clamp_min(1e-24).sqrt()
                return original(h,next(stages)/scale)
            with patch.object(c.model_module,'smooth_shrink',fixed_tau):
                per_snr.append(c.sqerr(model(*c.observed(test,snr).args()),truth))
        frozen.append(per_snr)
    frozen=np.stack(frozen)
    np.savez_compressed(c.OUT/'absolute_threshold.npz',squared_error=frozen,channel_power=power)
    scores=(10*np.log10(frozen.sum(-1)/power.sum())).mean(0)
    # Identical worlds at weak reference for three starts, with oracle input solely for diagnosis.
    weak=c.make_anchor(2026112418,range(32),None,-10.,snrs=[20],N=32,K=3,heldout_count=1,truth=True)
    o=c.observed(weak,20)
    result={}
    weak_err={}
    for name in ('spectral','zero','truth oracle'):
        weak_truth=torch.from_numpy(weak['g'])
        def start(*args):
            return weak_truth if name=='truth oracle' else torch.zeros_like(weak_truth)
        with (nullcontext() if name=='spectral' else patch.object(c.model_module,'spectral_initial',start)):
            errors=np.stack([c.sqerr(m(*o.args()),weak['g']) for m in c.MODELS])
        weak_err[name]=errors
        result[name]=float((10*np.log10(errors.sum(-1)/(abs(weak['g'])**2).sum())).mean())
    np.savez_compressed(c.OUT/'weak_initialization.npz',channel_power=(abs(weak['g'])**2).sum((-2,-1)),**weak_err)
    baseline=json.loads((c.OUT/'feature_results.json').read_text())['features']['original']['nmse']
    return dict(fixed_physical_tau_nmse=float(scores.mean()),fixed_physical_tau_delta=float(scores.mean()-baseline),
                fixed_physical_tau_by_snr=scores.tolist(),weak_reference_initialization=result)
if __name__=='__main__':
    with torch.inference_mode():
        out=run()
        print(out,flush=True)
        (c.OUT/'physical_controls.json').write_text(json.dumps(out,indent=2))
