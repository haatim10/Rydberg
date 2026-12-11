import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,time,csv,platform,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT/'tmp/Rydberg_gdap'
sys.path.insert(0,str(REPO))
sys.dont_write_bytecode=True
import numpy as np
import torch
from gdap_comparison.protocol import verify_archive,sha,load
from gdap_comparison.run import as_observations,old_method
from tcom_reliability_20261021 import study
OUT=Path(__file__).resolve().parent
NEG=REPO/'results/gdap_negative_snr_20261102'
METHODS=['receiver_9101','receiver_9102','receiver_9103','compact_sparse','em100']
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def write(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')

@torch.no_grad()
def main():
    if (OUT/'timing_window1.json').exists():
        raise RuntimeError('Timing already exists; no rerunning to choose favorable measurements.')
    _,policy=verify_archive()
    spec=json.loads((NEG/'protocol.json').read_text())
    for name,digest in spec['parent_implementation_hashes'].items():
        assert sha(REPO/name)==digest,name
    engine=study.engine()
    cells=[]
    for p in sorted((NEG/'observations').glob('*.npz')):
        a=load(p)
        assert float(a['snr']) in (-10.,-5.)
        pred=load(NEG/'replay'/p.name)
        assert str(pred['observation_sha256'])==sha(p)
        cells.append((p,a,pred))
    assert len(cells)==18
    write('protocol.json',dict(snrs=[-10,-5],methods=METHODS,windows=2,samples_per_setting_per_window=10,
          sampling='Window1 indices0:10; window2 indices10:20 of saved negative-SNR observations.',
          batch_size=1,cpu_threads=1,dtype='float64/complex128',N=32,K=3,P=30,
          method_order='Randomized observations and methods within each window; fixed seeds2026110301/02.',
          includes='Complete inference including initialization, filtering, solves, routing and triggered recovery.',
          excludes=['offline training','model loading','observation loading','BER decoding','output validation'],
          models='Three frozen fits timed separately; pooled learned percentiles do not represent an ensemble.',
          python=sys.version,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,
          negative_protocol_sha256=sha(NEG/'protocol.json'),script_sha256=sha(__file__),
          observation_hashes={p.name:sha(p) for p,_,_ in cells},
          note='Quick descriptive timing check; no new accuracy test, retuning or changes to archived experiments.'))
    # Warm every method at every setting, and verify the stored predictions.
    for p,a,pred in cells:
        obs=as_observations({k:a[k][:1] for k in ('z','s','b','sigma2')})
        names=list(pred['method_names'])
        for name in METHODS:
            value=old_method(obs,name,policy,engine).numpy()
            np.testing.assert_allclose(value,pred['estimates'][names.index(name),:1],atol=1e-10,rtol=1e-10)
    print('Frozen inputs verified; warmup complete.',flush=True)
    all_records=[]
    max_difference=0.
    for window in (1,2):
        rng=np.random.default_rng(2026110300+window)
        rows=[]
        for p,a,pred in cells:
            for i in range((window-1)*10,window*10):
                obs=as_observations({k:a[k][i:i+1] for k in ('z','s','b','sigma2')})
                rows.append((dict(snr=float(a['snr']),rsr=float(a['rsr']),regime=str(a['regime']),index=i),obs,pred))
        records=[]
        for wi in rng.permutation(len(rows)):
            meta,obs,pred=rows[wi]
            for mi in rng.permutation(len(METHODS)):
                name=METHODS[mi]
                begin=time.perf_counter_ns()
                value=old_method(obs,name,policy,engine).numpy()
                ms=(time.perf_counter_ns()-begin)/1e6
                expected=pred['estimates'][list(pred['method_names']).index(name),meta['index']:meta['index']+1]
                np.testing.assert_allclose(value,expected,atol=1e-10,rtol=1e-10)
                max_difference=max(max_difference,float(np.max(np.abs(value-expected))))
                records.append(dict(**meta,method=name,ms=ms,window=window))
        write(f'timing_window{window}.json',dict(records=records))
        all_records.extend(records)
        print(f'Window{window} complete: {len(records)} complete calls.',flush=True)
    summary=[]
    for snr in (-10.,-5.):
        for method in ['receiver_pooled',*METHODS]:
            row=dict(snr_db=snr,method=method)
            for window in (1,2):
                values=[r['ms'] for r in all_records if r['window']==window and r['snr']==snr and
                        (r['method'].startswith('receiver_') if method=='receiver_pooled' else r['method']==method)]
                row.update({f'window{window}_count':len(values),f'window{window}_median_ms':float(np.median(values)),
                            f'window{window}_p90_ms':float(np.quantile(values,.9)),f'window{window}_max_ms':max(values)})
            row['slower_p90_ms']=max(row['window1_p90_ms'],row['window2_p90_ms'])
            summary.append(row)
    write('summary.json',dict(summary=summary,predictions_match_archive=True,max_abs_difference=max_difference,total_timed_calls=len(all_records)))
    with (OUT/'runtime_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    for r in summary:
        if r['method'] in ('receiver_pooled','compact_sparse','em100'):
            print(json.dumps(r),flush=True)
    print('All timed outputs match archived estimates.',flush=True)

if __name__=='__main__':main()
