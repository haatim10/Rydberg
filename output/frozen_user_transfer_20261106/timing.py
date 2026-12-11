"""Two fixed timing windows, run only after all numerical jobs complete."""
import experiment as exp
import numpy as np
import torch,time,json,csv,platform
from pathlib import Path
OUT=Path(__file__).resolve().parent

@torch.no_grad()
def main():
    exp.verify()
    for k in exp.KS:assert (OUT/f'completed_K{k}.json').exists()
    if (OUT/'timing_window1.json').exists():raise RuntimeError('Timing already exists; do not repeat to select favorable times.')
    _,native=exp.models()
    configs={(ref,snr):exp.config(ref,snr) for ref in exp.REFS for snr in (0.,15.)}
    data=[]
    for k in exp.KS:
        for p in sorted((OUT/'raw').glob(f'K{k}_*.npz')):
            a=dict(np.load(p));data.append(a)
    def make_obs(a,snr,i):
        v=np.array([int(a['K'])*10**(-snr/10)])
        s=a['pilots'][i:i+1];b=a['reference'][i:i+1]
        z=abs(a['truth_g'][i:i+1]@s+b+np.sqrt(v)[:,None,None]*a['unit_noise'][i:i+1])
        return exp.Observations(*(torch.from_numpy(x) for x in (z,s,b,v)))
    def call(name,obs,ref,snr):
        return (exp.sparse_fast.estimate(obs,configs[(ref,snr)]) if name=='sparse_em' else native[int(name.rsplit('_',1)[1])].estimate(obs)).numpy()
    for a in data:
        for snr in (0.,15.):
            obs=make_obs(a,snr,0)
            for name in exp.METHODS:call(name,obs,float(a['rsr']),snr)
    all_records=[]
    for window in (1,2):
        rows=[]
        for a in data:
            for snr in (0.,15.):
                si=list(exp.SNRS).index(snr)
                for i in range((window-1)*3,window*3):
                    rows.append((a,snr,si,i,make_obs(a,snr,i)))
        records=[];rng=np.random.default_rng(2026110604+window)
        for ri in rng.permutation(len(rows)):
            a,snr,si,i,obs=rows[ri]
            for mi in rng.permutation(len(exp.METHODS)):
                name=exp.METHODS[mi]
                tick=time.perf_counter_ns();value=call(name,obs,float(a['rsr']),snr);ms=(time.perf_counter_ns()-tick)/1e6
                error=float(np.sum(abs(value-a['truth_g'][i:i+1])**2))
                np.testing.assert_allclose(error,a['errors'][si,mi,i],rtol=1e-8,atol=1e-8)
                records.append(dict(K=int(a['K']),rsr_db=float(a['rsr']),regime=str(a['regime']),snr_db=snr,index=i,method=name,ms=ms,window=window))
        exp.write(OUT/f'timing_window{window}.json',dict(records=records,cpu_threads=1,batch_size=1,complete_core_calls=True,excludes=['training','loading','observation generation','BER decoding','validation']))
        all_records+=records
        print('Timing window',window,'complete calls',len(records),flush=True)
    summary=[]
    for k in exp.KS:
        for snr in (0.,15.):
            for method in ['learned_pooled','sparse_em']:
                row=dict(K=k,snr_db=snr,method=method)
                for window in (1,2):
                    vals=[r['ms'] for r in all_records if r['K']==k and r['snr_db']==snr and r['window']==window and (r['method'].startswith('learned_') if method=='learned_pooled' else r['method']==method)]
                    row.update({f'window{window}_count':len(vals),f'window{window}_median_ms':float(np.median(vals)),f'window{window}_p90_ms':float(np.quantile(vals,.9))})
                row['slower_p90_ms']=max(row['window1_p90_ms'],row['window2_p90_ms']);summary.append(row)
    with (OUT/'runtime.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    exp.verify()
    exp.write(OUT/'runtime_summary.json',dict(summary=summary,total_calls=len(all_records),platform=platform.platform(),source_sha256=exp.sha(__file__),interpretation='Separate fits pooled, no ensemble. Slower p90 from two windows; descriptive hardware-dependent times, not deadlines. No recovery branch is executed in this SNR range.'))
    for row in summary:print(row['K'],row['snr_db'],row['method'],round(row['slower_p90_ms'],3),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);main()
