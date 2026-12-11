"""Prespecified secondary check of the rank-search iteration budget.

This does not retune the main estimators. It compares 25/100, 25/200, and
100/200 candidate/refit budgets on exactly the same first 32 physical anchors
in six specified cells. The small scope supports a diagnostic, not a new
full-grid superiority or convergence claim.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from .protocol import ROOT, DEFAULT_OUT, CONTROL_METHODS, freeze_or_verify, load, save, sha, write_json

OUT = ROOT / 'results/gdap_long_search_20261102'
COUNT = 32
SELECTION_STEPS = 100
FINAL_STEPS = 200
CELLS = tuple((regime, L, 12., snr)
              for regime, L in (('L2',2),('L4',4),('random3to7',None))
              for snr in (0.,20.))
BOOT_SEED = 2026110212
BOOT = 20000


def freeze(out):
    out = Path(out)
    _, digest = freeze_or_verify(out,count=COUNT,selection_steps=SELECTION_STEPS,
                                final_steps=FINAL_STEPS,snapshots=())
    scope = dict(
        diagnostic='Prespecified longer rank-search and refit budget sensitivity',
        comparison_protocol_sha256=digest,
        scope_note='The inherited protocol lists the parent153-cell population; ONLY these six cells belong to this diagnostic.',
        cells=[dict(regime=r,path_count=L,reference_db=ref,snr_db=snr) for r,L,ref,snr in CELLS],
        methods=list(CONTROL_METHODS),anchors_per_reference_regime=COUNT,
        independent_physical_anchors=96,condition_cases=192,
        anchor_indices=list(range(COUNT)),test_seed=2026102104,
        rank_candidates=list(range(1,17)),heldout_selection='Rician NLL, first21 fit/last9 validation',
        new_budget=dict(candidate_updates=SELECTION_STEPS,final_updates=FINAL_STEPS),
        paired_comparison_budgets=[dict(candidate_updates=25,final_updates=100),
                                   dict(candidate_updates=25,final_updates=200)],
        comparator_source='Main comparison raw estimates/errors restricted to the identical first32 observations; never compare against128-anchor means.',
        bootstrap_seed=BOOT_SEED,bootstrap_draws=BOOT,
        analysis='Paired resampling of32 anchors within each of3path-regime blocks; weights shared across twoSNRs, methods and budgets. All intervals descriptive.',
        decision='No winner selection or main-method retuning. Report all four methods and all six cells.',
    )
    path=out/'long_search_scope.json'
    if path.exists():
        existing=json.loads(path.read_text());existing.pop('frozen_unix',None)
        if existing != scope:
            raise RuntimeError('Frozen long-search diagnostic scope changed')
    else:
        write_json(path,dict(**scope,frozen_unix=time.time()))
    return digest,sha(path)


def run(out,digest,scope_digest,method=None):
    from .controls import estimate
    from .run import observations,result_arrays,label,check_cached
    out=Path(out)
    methods=(method,) if method else CONTROL_METHODS
    for regime,L,ref,snr in CELLS:
        cell=label(regime,ref,snr)
        a,source=observations(out,regime,L,ref,snr,COUNT,digest)
        for name in methods:
            destination=out/'controls'/name/f'{cell}.npz'
            if check_cached(destination,digest,source):
                cached=load(destination)
                assert str(cached['diagnostic_scope_sha256'])==scope_digest
                print('LONG SEARCH cached',name,cell,flush=True)
                continue
            started=time.perf_counter()
            g,diagnostics=estimate(a['z'],a['s'],a['b'],a['sigma2'],name,
                    selection_steps=SELECTION_STEPS,final_steps=FINAL_STEPS,
                    snapshots=(),selection='rician')
            diagnostics=dict(diagnostics);diagnostics.pop('snapshots',None)
            values=result_arrays([g],[name],a,source,digest)
            values.update(rank=np.asarray(diagnostics['rank']),
                          amplitude_selected_rank=np.asarray(diagnostics['amp_rank']),
                          diagnostic_scope_sha256=np.array(scope_digest))
            save(destination,**values)
            write_json(destination.with_suffix('.json'),dict(
                cell=cell,method=name,candidate_updates=SELECTION_STEPS,
                final_updates=FINAL_STEPS,diagnostics=diagnostics,
                batch_wall_seconds=time.perf_counter()-started,
                source_sha256=sha(destination),driver_sha256=sha(__file__),
                diagnostic_scope_sha256=scope_digest))
            print('LONG SEARCH',name,cell,f'{time.perf_counter()-started:.2f}s',flush=True)


def _check_record(record,path,protocol_digest,observation_path):
    assert str(record['protocol_sha256'])==protocol_digest,path
    assert str(record['observation_sha256'])==sha(observation_path),path
    assert np.isfinite(record['estimates']).all(),path
    assert np.isfinite(record['errors']).all(),path


def report(out,main_out,digest,scope_digest):
    from .run import label
    out,main_out=Path(out),Path(main_out)
    main_protocol=json.loads((main_out/'protocol.json').read_text())
    main_digest=sha(main_out/'protocol.json')
    assert main_protocol['count']==128
    assert main_protocol['selection_steps']==25 and main_protocol['final_steps']==100
    assert 200 in main_protocol['snapshots']
    budget_names=('25/100','25/200','100/200')
    methods=list(CONTROL_METHODS)
    records=[];sources={};paired_checks=[]
    for regime,_,ref,snr in CELLS:
        cell=label(regime,ref,snr)
        new_obs_path=out/'observations'/f'{cell}.npz'
        main_obs_path=main_out/'observations'/f'{cell}.npz'
        new_obs,main_obs=load(new_obs_path),load(main_obs_path)
        assert str(new_obs['protocol_sha256'])==digest
        assert str(main_obs['protocol_sha256'])==main_digest
        for key in ('z','s','b','sigma2','truth_g','truth_energy','indices','local_indices'):
            np.testing.assert_array_equal(new_obs[key],main_obs[key][:COUNT],err_msg=f'{cell}/{key}')
        paired_checks.append(cell)
        energy=new_obs['truth_energy']
        all_errors=[];rank_changes=[]
        for method in methods:
            new_path=out/'controls'/method/f'{cell}.npz'
            main_path=main_out/'controls'/method/f'{cell}.npz'
            new,old=load(new_path),load(main_path)
            _check_record(new,new_path,digest,new_obs_path)
            _check_record(old,main_path,main_digest,main_obs_path)
            assert str(new['diagnostic_scope_sha256'])==scope_digest
            assert list(map(str,new['method_names']))==[method]
            old_names=list(map(str,old['method_names']))
            for key in ('truth_energy','indices','local_indices'):
                np.testing.assert_array_equal(new[key],old[key][:COUNT])
            observed_error=np.sum(abs(new['estimates']-new_obs['truth_g'][None])**2,axis=(-2,-1))
            np.testing.assert_array_equal(new['errors'],observed_error)
            short100=old['errors'][old_names.index(method),:COUNT]
            short200=old['errors'][old_names.index(method+'_200'),:COUNT]
            all_errors.append(np.stack((short100,short200,new['errors'][0])))
            rank_changes.append(float(np.mean(old['rank'][:COUNT]!=new['rank'])))
            sources[str(new_path.relative_to(out))]=sha(new_path)
            sources['main/'+str(main_path.relative_to(main_out))]=sha(main_path)
        records.append(dict(cell=cell,regime=regime,rsr=ref,snr=snr,
                            errors=np.stack(all_errors),energy=energy,
                            rank_changed_fraction=rank_changes))
        sources[str(new_obs_path.relative_to(out))]=sha(new_obs_path)
        sources['main/'+str(main_obs_path.relative_to(main_out))]=sha(main_obs_path)
    rng=np.random.default_rng(BOOT_SEED)
    block_weights={regime:rng.multinomial(COUNT,np.full(COUNT,1/COUNT),size=BOOT).T.astype(float)
                   for regime in ('L2','L4','random3to7')}
    points=[];boots=[];cells=[]
    for record in records:
        e,energy=record['errors'],record['energy']
        weights=block_weights[record['regime']]
        point=10*np.log10(np.maximum(e.sum(-1),1e-300)/energy.sum())
        boot=10*np.log10(np.maximum(e@weights,1e-300)/(energy@weights)[None,None,:])
        points.append(point);boots.append(boot)
        rows={}
        for i,method in enumerate(methods):
            rows[method]=dict(
                budgets={budget:dict(nmse_db=float(point[i,j]),
                            ci95_db=np.quantile(boot[i,j],[.025,.975]).tolist())
                         for j,budget in enumerate(budget_names)},
                rank_changed_fraction=record['rank_changed_fraction'][i])
        cells.append(dict(cell=record['cell'],regime=record['regime'],rsr=record['rsr'],snr=record['snr'],methods=rows))
    overall=np.mean(points,axis=0);overall_boot=np.mean(boots,axis=0)
    values={}
    for i,method in enumerate(methods):
        values[method]=dict(
            budgets={budget:dict(mean_setting_nmse_db=float(overall[i,j]),
                        ci95_db=np.quantile(overall_boot[i,j],[.025,.975]).tolist())
                     for j,budget in enumerate(budget_names)},
            longer_search_gain_db=float(overall[i,1]-overall[i,2]),
            longer_search_ci95_db=np.quantile(overall_boot[i,1]-overall_boot[i,2],[.025,.975]).tolist(),
            total_budget_gain_db=float(overall[i,0]-overall[i,2]),
            total_budget_ci95_db=np.quantile(overall_boot[i,0]-overall_boot[i,2],[.025,.975]).tolist(),
            rank_changed_fraction=float(np.mean([r['rank_changed_fraction'][i] for r in records])))
    summary=dict(status='complete',diagnostic_scope_sha256=scope_digest,
        main_protocol_sha256=main_digest,comparison_protocol_sha256=digest,
        exact_observation_pairing_verified_cells=paired_checks,
        count_per_cell=COUNT,cells=cells,methods=values,budget_order=budget_names,
        independent_anchors=96,condition_cases=192,bootstrap_draws=BOOT,
        interpretation='Prespecified six-cell diagnostic on first32 of the same main-bank anchors. No main-estimator retuning; no global convergence claim. Intervals descriptive and conditional on this subset.',
        sources=sources)
    write_json(out/'long_search_summary.json',summary)
    with (out/'long_search_table.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['cell','method','candidate_updates','final_updates','nmse_db','rank_changed_fraction'])
        writer.writeheader()
        for cell in cells:
            for method,row in cell['methods'].items():
                for budget,score in row['budgets'].items():
                    selection,refit=map(int,budget.split('/'))
                    writer.writerow(dict(cell=cell['cell'],method=method,candidate_updates=selection,
                        final_updates=refit,nmse_db=score['nmse_db'],rank_changed_fraction=row['rank_changed_fraction']))
    _plots(summary,out)
    print(json.dumps(dict(status='complete',cells=len(cells),summary=str(out/'long_search_summary.json'))),flush=True)


def _plots(summary,out):
    os.environ.setdefault('MPLCONFIGDIR','/private/tmp/gdap-long-search-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    labels={'gdap':'Affine GDAP','fast_gdap':'Affine Fast GDAP',
            'hs1':'Rician HS-GS (1 sweep)','hs4':'Rician HS-GS (4 sweeps)'}
    folder=Path(out)/'figures';folder.mkdir(exist_ok=True)
    methods=list(CONTROL_METHODS);budgets=summary['budget_order']
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    colors=['#777777','#D55E00','#0072B2']
    x=np.arange(len(methods))
    for j,budget in enumerate(budgets):
        points=np.array([summary['methods'][m]['budgets'][budget]['mean_setting_nmse_db'] for m in methods])
        ci=np.array([summary['methods'][m]['budgets'][budget]['ci95_db'] for m in methods])
        axes[0].vlines(x+(j-1)*.18,ci[:,0],ci[:,1],color=colors[j],lw=1.2)
        axes[0].plot(x+(j-1)*.18,points,'o',color=colors[j],label=budget+' updates')
    axes[0].set_xticks(x,[labels[m] for m in methods],rotation=15,ha='right')
    axes[0].set_ylabel('Mean condition-level NMSE (dB)')
    axes[0].set_title('Candidate / final-update budgets')
    axes[0].legend(frameon=False)
    gain=np.array([summary['methods'][m]['longer_search_gain_db'] for m in methods])
    ci=np.array([summary['methods'][m]['longer_search_ci95_db'] for m in methods])
    axes[1].hlines(x,ci[:,0],ci[:,1],color='#0072B2',lw=1.5)
    axes[1].plot(gain,x,'o',color='#0072B2')
    axes[1].set_yticks(x,[labels[m] for m in methods]);axes[1].invert_yaxis()
    axes[1].axvline(0,color='#888888',lw=1)
    axes[1].set_xlabel('Gain from longer rank search (dB)')
    axes[1].set_title('25 to 100 candidate updates; final fit fixed at 200')
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Prespecified longer-search diagnostic — paired 95% intervals',fontsize=14)
    fig.text(.5,.01,'RSR 12 dB; SNR 0 and 20 dB; paths 2, 4, random 3–7; 32 shared anchors per regime. No retuning.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.95))
    for ext in ('png','pdf','svg'):
        fig.savefig(folder/f'gdap_long_search.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['freeze','run','report'],required=True)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--main-output',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--method',choices=CONTROL_METHODS)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    digest,scope_digest=freeze(args.output)
    if args.stage=='freeze':
        print(json.dumps(dict(status='frozen',scope=str(args.output/'long_search_scope.json'),
                              sha256=scope_digest,cells=len(CELLS),cases=192)),flush=True)
    elif args.stage=='run':
        run(args.output,digest,scope_digest,args.method)
    else:
        report(args.output,args.main_output,digest,scope_digest)


if __name__=='__main__':
    main()
