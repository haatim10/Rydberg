"""Small paired dictionary-alignment diagnostic; no frozen source is edited."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import csv
import hashlib
import json
import time
from contextlib import contextmanager
import numpy as np
import torch
from gdap_comparison.protocol import verify_archive
from gdap_comparison.controls import estimate as control_estimate
from sahure.data import Observations
from tcom_reliability_20261021 import study
from tcom_runtime_bypass_20261017 import sparse_fast

OUT=ROOT.parents[1]/'output/grid_mismatch_quick_20261102'
SEED=2026110211
OFFSETS=(0.,.25,.5)
SNRS=(0.,15.)
COUNT=128
CanonicalFrame=sparse_fast.AngleFrame


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def shifted_class(offset):
    class ShiftedFrame:
        def __init__(self,n,d,backend='fft'):
            self.base=CanonicalFrame(n,d,backend)
            self.phase=np.exp(-1j*np.arange(n)*(2*np.pi*offset/d))[:,None]
        def forward(self,x):return self.phase*self.base.forward(x)
        def adjoint(self,g):return self.base.adjoint(self.phase.conj()*g)
    return ShiftedFrame


@contextmanager
def shifted_dictionary(offset):
    # This replacement affects this isolated process only; always restore it.
    previous=sparse_fast.AngleFrame
    sparse_fast.AngleFrame=shifted_class(offset)
    try:yield
    finally:sparse_fast.AngleFrame=previous


def main():
    started=time.time();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'summary.json').exists():raise RuntimeError('Completed diagnostic already exists; refusing to overwrite')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    _,receiver_policy=verify_archive()
    sparse_policy=json.loads((ROOT/'results/tcom_filter_continuation_20261019/policy.json').read_text())
    configs={f'{snr:g}':sparse_policy['compact_choices']['12'][f'{snr:g}']['config'] for snr in SNRS}
    setup=dict(seed=SEED,frame_check_seed=2026110212,bootstrap_seed=2026110213,
        N=32,K=3,P=30,rsr_db=12.,paths_per_user=4,independent_anchors=COUNT,snrs_db=SNRS,
        truth_dictionary_size=128,minimum_circular_support_separation_bins=8,
        offset_bins=OFFSETS,offset_definition='delta_frequency=2*pi*offset_bins/active_solver_dictionary_size',
        pairing='Same channels,pilots,reference and standardized complex Gaussian noise across SNR; observations fixed across dictionary offsets.',
        channel_power='Independent gains CN(0,1/4); no realized-power normalization.',
        configs=configs,hs1=dict(selection='rician',ranks=list(range(1,17)),selection_steps=25,final_steps=100),
        receiver='Frozen complete receiver,three independently scored fits9101/9102/9103; no retraining.',
        metric='Per condition10log10(sum squared Frobenius channel errors/sum channel energies); receiver averages three fit-level dB metrics,not predictions.',
        source_sha256=sha(__file__),sparse_source_sha256=sha(ROOT/'tcom_runtime_bypass_20261017/sparse_fast.py'),
        sparse_policy_sha256=sha(ROOT/'results/tcom_filter_continuation_20261019/policy.json'),
        receiver_policy_sha256=sha(ROOT/'results/tcom_reliability_20261021/policy.json'),
        controls_source_sha256=sha(ROOT/'gdap_comparison/controls.py'))
    write(OUT/'setup.json',setup)
    print('SETUP frozen',json.dumps(dict(seed=SEED,count=COUNT,configs=configs)),flush=True)
    rng=np.random.default_rng(setup['frame_check_seed']);checks=[]
    for d in (128,256):
        for offset in OFFSETS:
            frame=shifted_class(offset)(32,d)
            x=rng.normal(size=(2,d,3))+1j*rng.normal(size=(2,d,3))
            g=rng.normal(size=(2,32,3))+1j*rng.normal(size=(2,32,3))
            lhs=np.vdot(frame.forward(x),g);rhs=np.vdot(x,frame.adjoint(g))
            adjoint_error=float(abs(lhs-rhs)/max(abs(lhs),abs(rhs),1.))
            frame_error=float(np.max(abs(frame.forward(frame.adjoint(g))-(d/32)*g)))
            assert adjoint_error<1e-12 and frame_error<1e-11
            checks.append(dict(dictionary=d,offset_bins=offset,adjoint_relative_error=adjoint_error,tight_frame_max_error=frame_error))
    # Preserve the project's exact Gaussian pilot/reference/noise generation.
    anchor=study.make_anchor(SEED,range(COUNT),4,12.,truth=True,snrs=SNRS)
    s=anchor['s'][...,:30];b=anchor['b'][...,:30];noise=anchor['unit_noise'][...,:30]
    g=np.empty((COUNT,32,3),np.complex128);support=np.empty((COUNT,3,4),int);gains=np.empty((COUNT,3,4),np.complex128)
    for i in range(COUNT):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,0x47524944,i]))
        for k in range(3):
            selected=[]
            while len(selected)<4:
                candidate=int(rng.integers(128))
                if all(min(abs(candidate-j),128-abs(candidate-j))>=8 for j in selected):selected.append(candidate)
            support[i,k]=selected
            alpha=(rng.normal(size=4)+1j*rng.normal(size=4))/np.sqrt(8)
            gains[i,k]=alpha;frequencies=-np.pi+2*np.pi*np.asarray(selected)/128
            g[i,:,k]=np.exp(-1j*np.arange(32)[:,None]*frequencies)@alpha
    energy=np.sum(abs(g)**2,axis=(-2,-1))
    np.testing.assert_allclose(np.mean(abs(b)**2,axis=(-2,-1)),10**1.2,rtol=1e-13)
    # All true frequencies lie on both unshifted dictionaries.
    np.testing.assert_array_equal((2*support)%256/2,support)
    engine=study.engine();print('Models loaded; numeric checks passed',flush=True)
    rows=[];hs_est=[];hs_rank=[];receiver_est=[];sparse_est=[];observations=[];initials=[];delta_rows=[]
    weights=np.random.default_rng(setup['bootstrap_seed']).multinomial(COUNT,np.full(COUNT,1/COUNT),size=2000).T
    def score(estimates):
        errors=np.sum(abs(estimates-g)**2,axis=(-2,-1))
        return errors,10*np.log10(np.maximum(errors.sum(-1),1e-300)/energy.sum())
    for snr in SNRS:
        variance=np.full(COUNT,3*10**(-snr/10));z=np.abs(g@s+b+np.sqrt(variance)[:,None,None]*noise)
        observations.append(z);obs=Observations(*(torch.from_numpy(a) for a in (z,s,b,variance)))
        initial=sparse_fast.spectral_initial(z,s,b);initials.append(initial)
        receivers=np.stack([study.estimate_method(obs,f'receiver_{seed}',receiver_policy,engine).numpy() for seed in (9101,9102,9103)])
        receiver_est.append(receivers);receiver_errors,receiver_db=score(receivers);receiver_value=float(receiver_db.mean())
        print('SNR',snr,'receiver complete',flush=True)
        hs,diag=control_estimate(z,s,b,variance,'hs1',selection_steps=25,final_steps=100,selection='rician')
        hs_est.append(hs);hs_rank.append(diag['rank']);_,hs_db=score(hs)
        print('SNR',snr,'HS1 complete',flush=True)
        cfg=configs[f'{snr:g}'];predictions=[]
        for offset in OFFSETS:
            frame=shifted_class(offset)(32,cfg['dictionary_size'])
            restored=frame.forward((32/cfg['dictionary_size'])*frame.adjoint(initial))
            init_error=float(np.max(abs(restored-initial)));assert init_error<1e-11
            with shifted_dictionary(offset):prediction=sparse_fast.estimate(obs,cfg).numpy()
            if offset==0:
                canonical=sparse_fast.estimate(obs.batch(slice(0,2)),cfg).numpy()
                parity=float(np.max(abs(prediction[:2]-canonical)));assert parity<1e-10
            else:parity=None
            predictions.append(prediction);_,value=score(prediction)
            checks.append(dict(snr_db=snr,offset_bins=offset,fixed_initializer_max_error=init_error,offset_zero_canonical_max_error=parity))
            rows.extend([dict(snr_db=snr,offset_bins=offset,method=name,nmse_db=float(val)) for name,val in
                         [('compact_sparse',value),('hs1',hs_db),('receiver_mean',receiver_value)]])
            print('SNR',snr,'offset',offset,'sparse NMSE',float(value),flush=True)
        predictions=np.stack(predictions);sparse_est.append(predictions);errors,points=score(predictions)
        boot=10*np.log10(np.maximum(errors@weights,1e-300)/(energy@weights)[None])
        for oi,offset in enumerate(OFFSETS):
            delta_rows.append(dict(snr_db=snr,offset_bins=offset,nmse_change_from_aligned_db=float(points[oi]-points[0]),
                paired_ci95_db=np.quantile(boot[oi]-boot[0],[.025,.975]).tolist(),bootstrap_replicates=2000,
                interpretation='Positive means worse than aligned dictionary; descriptive paired channel bootstrap.'))
    sparse_est=np.stack(sparse_est);hs_est=np.stack(hs_est);receiver_est=np.stack(receiver_est)
    np.savez_compressed(OUT/'results.npz',truth_g=g,truth_energy=energy,pilots=s,reference=b,unit_noise=noise,
        observations=np.stack(observations),initial_g=np.stack(initials),snrs_db=np.array(SNRS),offset_bins=np.array(OFFSETS),
        support_indices_128=support,path_gains=gains,hs1_estimates=hs_est,hs1_ranks=np.stack(hs_rank),
        receiver_estimates=receiver_est,sparse_estimates=sparse_est,
        hs1_errors=np.sum(abs(hs_est-g)**2,axis=(-2,-1)),receiver_errors=np.sum(abs(receiver_est-g)**2,axis=(-2,-1)),
        sparse_errors=np.sum(abs(sparse_est-g)**2,axis=(-2,-1)))
    summary=dict(status='complete',setup=setup,configs=configs,rows=rows,paired_sparse_deltas=delta_rows,checks=checks,
        elapsed_seconds=time.time()-started,results_sha256=sha(OUT/'results.npz'),
        interpretation='Small synthetic dictionary-alignment diagnostic. Not a representative-channel benchmark or a proof of universal grid-free superiority. No BER/timing measured.')
    with (OUT/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['snr_db','offset_bins','method','nmse_db']);writer.writeheader();writer.writerows(rows)
    write(OUT/'summary.json',summary)
    (OUT/'README.txt').write_text('PAIRED DICTIONARY-ALIGNMENT DIAGNOSTIC\n\n128 independent four-path/user channels on a128-column spatial-frequency grid; N32,K3,P30,reference12dB; SNR0/15dB. Canonical pilots,reference and standardized noise are shared; every estimator sees the same observations. Only the sparse dictionary origin changes by0,quarter,half of its OWN dictionary-bin width. No original scientific code or checkpoint is changed.\n\nSparse penalty and outer/inner budgets remain frozen at each SNR. Its initial channel remains identical after shifted-frame coefficient initialization. HS1 uses its own21/9Ricianrankselection(25steps) then100-stepall-pilotrefit. Three frozen receiver fits are separately scored. The displayed receiver averages their dB metrics,not estimates.\n\nNMSE is10log10(sum channel-error energy/sum true-channel energy). Paired2000-draw bootstrap intervals compare sparse offsets to aligned. This on-grid synthetic diagnostic is not the original random-angle population and establishes no universal causal or publication claim. No BER or runtime was measured. setup.json declares seeds/configurations; results.npz retains observations,predictions and per-anchor errors.\n')
    print('COMPLETE',OUT,'seconds',time.time()-started,flush=True)


if __name__=='__main__':main()
