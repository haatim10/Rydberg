"""Frozen-weight user-count transfer; original research tree is read-only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,time,hashlib,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT/'tmp/Rydberg_gdap'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO));sys.dont_write_bytecode=True
import numpy as np
import torch
from sahure.train import load_model
from sahure.data import Observations
from tcom_runtime_repair_20261020.native import NativeEstimator
from tcom_runtime_bypass_20261017 import sparse_fast
from tcom_start_ablation_20261020.starts import adaptive_path
from tcom_incumbent_guard_20261019 import risk_data
from gdap_comparison.protocol import verify_archive

KS=(3,4,6,8); SNRS=(-10.,-5.,0.,5.,10.,15.); REFS=(5.,12.,20.)
REGIMES=(('L2',2),('L4',4),('random3to7',None)); FITS=(9101,9102,9103)
COUNT=128;SEED=2026110601;SMOKE_SEED=2026110602;BOOT_SEED=2026110603
POLICY=REPO/'results/tcom_filter_continuation_20261019/policy.json'
METHODS=[f'learned_{s}' for s in FITS]+['sparse_em']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def models():
    original={s:load_model(adaptive_path(s),dtype=torch.float64)[0].eval() for s in FITS}
    for model in original.values():
        for parameter in model.parameters():parameter.requires_grad_(False)
    return original,{s:NativeEstimator(m) for s,m in original.items()}
def config(ref,snr):
    policy=json.loads(POLICY.read_text())
    return policy['compact_choices'][f'{ref:g}'][f'{max(snr,0):g}']['config']
def seed_for(k,ref,base=SEED):return int(base)*10000+int(k)*100+int(ref)
def anchor(k,ref,L,ids,base=SEED):
    return risk_data.make_anchor(seed_for(k,ref,base),ids,L,ref,N=32,K=k,truth=True,snrs=SNRS,heldout_count=1)
def obs_from(a,snr):return risk_data.observed(a,snr,P=30)
def call(name,obs,native,ref,snr):
    return (sparse_fast.estimate(obs,config(ref,snr)) if name=='sparse_em' else native[int(name.rsplit('_',1)[1])].estimate(obs)).numpy()

def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    for path,h in p['source_hashes'].items():assert sha(ROOT/path)==h,path
    for path,h in p['checkpoint_hashes'].items():assert sha(ROOT/path)==h,path
    assert p['experiment_sha256']==sha(__file__)
    return p

@torch.no_grad()
def freeze():
    if (OUT/'protocol.json').exists():verify();print('Existing frozen protocol verified.');return
    old,_=verify_archive()
    paths=[Path(__file__),POLICY,REPO/'sahure/model.py',REPO/'sahure/math.py',REPO/'tcom_runtime_repair_20261020/native.py',REPO/'tcom_runtime_bypass_20261017/sparse_fast.py',REPO/'tcom_incumbent_guard_20261019/risk_data.py',REPO/'sahure_expansion/data.py',REPO/'rydberg_sim/monte_carlo.py',REPO/'rydberg_sim/channel.py',REPO/'rydberg_sim/pilots.py',REPO/'rydberg_sim/track_b_drivers.py']
    p=dict(name='Frozen learned-core transfer to more users',users=KS,snr_db=SNRS,reference_db=REFS,path_regimes=REGIMES,N=32,P=30,
        anchors_per_reference_path_group=COUNT,physical_anchors_per_K=9*COUNT,channel_observation_cases_per_K=9*COUNT*len(SNRS),
        fits=FITS,methods=METHODS,seed=SEED,smoke_seed=SMOKE_SEED,bootstrap_seed=BOOT_SEED,bootstrap_replicates=2000,
        source_hashes={str(x.relative_to(ROOT)):sha(x) for x in paths},checkpoint_hashes={str(adaptive_path(s).relative_to(ROOT)):sha(adaptive_path(s)) for s in FITS},experiment_sha256=sha(__file__),
        checkpoints='Original context30 adaptive best checkpoints. No fitting, calibration, optimizer, best-seed selection or adaptation.',
        estimator='Ten-stage learned adaptive core only. Complete-receiver recovery is K=3-specific and unused. At K=3 this core equals the complete receiver over the tested SNR range.',
        sparse_settings={f'{r:g}/{s:g}':config(r,s) for r in REFS for s in SNRS},
        sparse_transfer='Same frozen coefficient penalty multiplier, dictionary size, outer and inner counts for a given nominal SNR/reference for every K. Negative SNR clamps to original zero-SNR policy. Use known K and supplied variance for nominal SNR instead of the old K=3-specific router. Lambda retains factor*sqrt(v*P*log(D)).',
        matching='Both estimators get identical Z,S,B,v and same spectral initializer; neither sees true G, angles, path counts or realized channel norms. Three fits scored separately, never ensembled.',
        simulation='Original screened continuous-angle ULA simulator, equal expected per-user power, Gaussian pilots, deterministic repeated reference, circular Gaussian field noise. No realized channel-power normalization.',
        normalization='Nominal total SNR=K/v. Reference is fixed relative to expected one-user received power. Thus v=K*10^(-SNR/10), |B|^2=10^(RSR/10). Increasing K reduces P/(2K) and reference-to-total-signal ratio; this is fixed-pilot system transfer, not isolated neural extrapolation.',
        pairing='Same physical anchors and standardized noise across SNR within each K/reference/path block; independent RNG domains across K/reference, disjoint path-regime trial offsets.',
        primary_metric='Per setting10log10(sum channel error energy / sum true channel energy). Mean dB across3 fits, then9 reference/path settings, matching existing presentation aggregation.',
        secondary_metrics=['pooled linear NMSE converted to dB','individual fit scores','fraction per-channel normalized error >1','gain versus Sparse EM by reference/path'],
        uncertainty='Pointwise descriptive paired95% bootstrap intervals; resample128 physical anchors independently within9 blocks and share draws acrossSNR/method/fit. No multiplicity correction or general-population guarantee.',
        failure_policy='No dropped cases. Abort and preserve failure details on nonfinite predictions. No selecting a favorable seed or changing budgets after inspecting scores.',
        timing='Separate single-thread complete-core calls after all accuracy jobs finish; two randomized passes, first3/next3 saved anchors per block at0 and15dB, all methods; no training/loading/BER.',
        limitations=['Only the original channel family and three reference strengths.','No retrained same-K model, so degradation cannot be attributed solely to lack of retraining.','No BER claim; this evaluates channel estimation.','Different method-specific computation budgets; no equal-time frontier.'])
    write(OUT/'protocol.json',p)
    original,native=models();checks=[]
    for k in KS:
        a=anchor(k,12.,4,range(2),SMOKE_SEED);obs=obs_from(a,5.)
        assert obs.s.shape==(2,k,30)
        np.testing.assert_allclose(obs.sigma2.numpy(),k*10**(-.5),rtol=1e-14)
        for fit in FITS:
            fast=native[fit].estimate(obs).numpy();slow=original[fit](*obs.args()).numpy()
            np.testing.assert_allclose(fast,slow,atol=1e-8,rtol=1e-8)
            perm=np.arange(k)[::-1].copy()
            permobs=Observations(obs.z,obs.s[:,perm],obs.b,obs.sigma2)
            permuted=native[fit].estimate(permobs).numpy()
            np.testing.assert_allclose(permuted,fast[:,:,perm],atol=1e-8,rtol=1e-8)
            checks.append(dict(K=k,fit=fit,native_canonical_max_error=float(np.max(abs(fast-slow))),permutation_max_error=float(np.max(abs(permuted-fast[:,:,perm])))))
        sparse=sparse_fast.estimate(obs,config(12.,5.)).numpy();assert sparse.shape==(2,32,k) and np.isfinite(sparse).all()
    # Confirm K=3 core has the exact archived meaning at negative SNR.
    negative=REPO/'results/gdap_negative_snr_20261102'
    file='L4_rsr12_snr-5.npz'
    a=dict(np.load(negative/'observations'/file));pred=dict(np.load(negative/'replay'/file))
    obs=Observations(*(torch.from_numpy(a[x][:2]) for x in ('z','s','b','sigma2')))
    for fit in FITS:
        expected=pred['estimates'][list(pred['method_names']).index(f'receiver_{fit}'),:2]
        np.testing.assert_allclose(native[fit].estimate(obs).numpy(),expected,atol=1e-8,rtol=1e-8)
    np.testing.assert_allclose(sparse_fast.estimate(obs,config(12.,-5.)).numpy(),pred['estimates'][list(pred['method_names']).index('compact_sparse'),:2],atol=1e-8,rtol=1e-8)
    write(OUT/'checks.json',dict(passed=True,shape_parity_permutation=checks,archived_K3_complete_and_sparse_parity=True))
    print('Protocol frozen; all four user counts pass native/canonical and permutation checks.',flush=True)

@torch.no_grad()
def run(k):
    verify();assert json.loads((OUT/'checks.json').read_text())['passed']
    _,native=models();dest=OUT/'raw';dest.mkdir(exist_ok=True)
    started=time.monotonic()
    for regime,L in REGIMES:
        for ref in REFS:
            path=dest/f'K{k}_{regime}_rsr{ref:g}.npz'
            if path.exists():
                assert str(np.load(path)['protocol_sha256'])==sha(OUT/'protocol.json');continue
            a=anchor(k,ref,L,range(COUNT));g=a['g'];energy=np.sum(abs(g)**2,axis=(-2,-1))
            errors=[];snapshots=[];initial_errors=[];stage_stats=[]
            for snr in SNRS:
                obs=obs_from(a,snr)
                np.testing.assert_allclose(obs.sigma2.numpy(),k*10**(-snr/10),rtol=1e-14)
                z,s,b,v=[x.numpy() for x in obs.args()]
                np.testing.assert_allclose(z,abs(g@s+b+np.sqrt(v)[:,None,None]*a['unit_noise'][...,:30]),atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(np.mean(abs(b)**2),10**(ref/10),rtol=1e-13)
                initial=sparse_fast.spectral_initial(z,s,b)
                initial_errors.append(np.sum(abs(initial-g)**2,axis=(-2,-1)))
                cell=[];saved=[]
                for name in METHODS:
                    value=call(name,obs,native,ref,snr)
                    assert value.shape==g.shape and np.isfinite(value).all(),(k,regime,ref,snr,name)
                    e=np.sum(abs(value-g)**2,axis=(-2,-1));cell.append(e);saved.append(value[:2])
                errors.append(cell);snapshots.append(saved)
                print(f'K{k} {regime} RSR{ref:g} SNR{snr:g} complete',flush=True)
            gram=a['s'][...,:30]@a['s'][...,:30].conj().swapaxes(-1,-2)
            np.savez_compressed(path,K=k,regime=regime,rsr=ref,snrs=SNRS,methods=METHODS,truth_g=g,truth_energy=energy,
                pilots=a['s'][...,:30],reference=a['b'][...,:30],unit_noise=a['unit_noise'][...,:30],paths=a['paths'],
                errors=np.array(errors),snapshot_estimates=np.array(snapshots),initial_errors=np.array(initial_errors),
                pilot_gram_condition=np.linalg.cond(gram),protocol_sha256=sha(OUT/'protocol.json'))
            print(f'SAVED {path.name}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    verify();write(OUT/f'completed_K{k}.json',dict(status='complete',K=k,elapsed_seconds=time.monotonic()-started,files={p.name:sha(p) for p in sorted(dest.glob(f'K{k}_*.npz'))}))

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);p.add_argument('--users',type=int,choices=KS);args=p.parse_args()
    if args.stage=='freeze':freeze()
    else:run(args.users)
