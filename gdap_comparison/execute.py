"""Bounded parallel accuracy jobs, followed by isolated complete-call timing."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/gdap_comparison_20261102'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--skip-timing',action='store_true')
    a=parser.parse_args()
    logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    started=time.time()
    completed=[]
    def status(stage,remaining):
        counts={'replay':len(list((OUT/'replay').glob('*.npz'))),
                'ber':len(list((OUT/'ber').glob('*.npz')))}
        for m in ('gdap','fast_gdap','hs1','hs4'):
            counts[m]=len(list((OUT/'controls'/m).glob('*.npz')))
        record=dict(stage=stage,remaining_jobs=remaining,completed_jobs=completed,
                    cell_counts=counts,elapsed_seconds=time.time()-started,updated_unix=time.time())
        (OUT/'execution_status.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps({k:record[k] for k in ('stage','remaining_jobs','cell_counts','elapsed_seconds')}),flush=True)
    def run(job):
        name,args=job
        with (logs/f'{name}.log').open('a') as stream:
            result=subprocess.run([sys.executable,'-m','gdap_comparison.run',*args,'--snapshots','200'],
                                  cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} failed with exit{result.returncode}; see{logs/name}.log')
        return name
    def parallel(stage,jobs):
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures={pool.submit(run,j):j[0] for j in jobs}
            while futures:
                done,_=wait(futures,timeout=30,return_when=FIRST_COMPLETED)
                for future in done:
                    name=futures.pop(future)
                    completed.append(future.result())
                    print('COMPLETED',name,flush=True)
                status(stage,len(futures))
    blocks=[(ref,regime) for ref in (5,12,20) for regime in ('L2','L4','random3to7')]
    replay=[(f'replay_r{ref}_{regime}',['--stage','replay','--reference',str(ref),'--regime',regime])
            for ref,regime in blocks]
    parallel('replay',replay)
    controls=[(f'{method}_r{ref}_{regime}',['--stage','control','--reference',str(ref),'--regime',regime,'--methods',method])
              for method in ('gdap','fast_gdap','hs1','hs4') for ref,regime in blocks]
    parallel('controls',controls)
    ber=[(f'ber_r{ref}_{regime}',['--stage','ber','--reference',str(ref),'--regime',regime])
         for ref,regime in blocks]
    parallel('ber',ber)
    if not a.skip_timing:
        for window in (1,2):
            path=OUT/f'timing_window{window}.json'
            if path.exists():
                completed.append(f'timing_window{window}_previously_completed')
                continue
            status(f'isolated_timing_window{window}',1)
            completed.append(run((f'timing_window{window}',['--stage','timing','--window',str(window)])))
    status('complete',0)

if __name__=='__main__':main()
