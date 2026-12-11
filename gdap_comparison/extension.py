"""Separately frozen negative-SNR extension of the matched GDAP experiment.

The original0--60dB campaign and its prespecified primary comparisons remain
unchanged. This extension reuses its physical anchors at-10 and-5dB, with no
retuning, retraining, estimator changes or additional timing claims.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .protocol import (ROOT,DEFAULT_OUT,REPLAY_METHODS,CONTROL_METHODS,GROUPS,
                       load,save,sha,write_json,verify_archive)
from . import run as common
from .controls import estimate
from tcom_reliability_20261021 import study
from tcom_reliability_20261021.ber import data_for
from tcom_followups_20261017.ber_detector import detect,hypotheses

NEGATIVE_SNRS=(-10.,-5.)
DEFAULT_EXTENSION=ROOT/'results/gdap_negative_snr_20261102'


def freeze(out,parent):
    original=json.loads((parent/'protocol.json').read_text())
    parent_digest=sha(parent/'protocol.json')
    verify_archive()
    for name,digest in original['implementation_hashes'].items():
        if sha(ROOT/name)!=digest:
            raise RuntimeError(f'Parent frozen implementation changed: {name}')
    if (original['count'],original['selection_steps'],original['final_steps'],original['snapshots'])!=(128,25,100,[200]):
        raise ValueError('This extension requires the declared128-anchor25/100+200 parent protocol')
    spec=dict(name='Negative-SNR extension of the frozen affine GDAP receiver comparison',version=1,
        parent_directory=str(parent.resolve()),parent_protocol_sha256=parent_digest,
        N=original['N'],K=original['K'],P=original['P'],count=original['count'],snrs=list(NEGATIVE_SNRS),
        rsrs=original['rsrs'],regimes=original['regimes'],seeds=original['seeds'],
        selection_steps=original['selection_steps'],final_steps=original['final_steps'],snapshots=original['snapshots'],
        replay_methods=original['replay_methods'],control_methods=original['control_methods'],groups=original['groups'],
        test_seed=original['test_seed'],data_seed=original['data_seed'],
        bootstrap_seed=2026110209,bootstrap_replicates=20000,
        parent_implementation_hashes=original['implementation_hashes'],
        checkpoint_hashes=original['checkpoint_hashes'],source_hashes=original['source_hashes'],
        extension_source_sha256=sha(__file__),
        policy='All original estimator settings and checkpoints remain fixed. Negative-SNR cases use the existing operational policy, including existing lookup clamping. No additional search or fitting choices are made from test results.',
        observations='Same1152 parent physical channel/pilot/reference/standardized-noise anchors. Add18conditions(-10,-5dB)*3references*3pathgroups. VarianceK*10^(-SNR/10). All methods share the same observations.',
        inference='Post-hoc requested range extension, descriptive paired95% intervals only. The original153-setting primary tests and summaries remain unchanged; this is not an independent new confirmation.',
        timing='No new inference timing claim; extension workers must be idle or paused during main isolated timing windows.')
    out.mkdir(parents=True,exist_ok=True)
    path=out/'protocol.json'
    with (out/'protocol.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            existing=json.loads(path.read_text());existing.pop('frozen_unix',None)
            if existing!=spec:
                raise RuntimeError('Negative-SNR extension configuration changed')
        else:
            write_json(path,dict(**spec,frozen_unix=time.time()))
    return spec,sha(path)


def selected_cells(spec,args):
    return [(r,L,float(ref),float(snr)) for r,L in spec['regimes'] for ref in spec['rsrs'] for snr in spec['snrs']
            if (args.reference is None or ref==args.reference)
            and (args.regime is None or r==args.regime)
            and (args.snr is None or snr==args.snr)]


def observations(out,parent,regime,L,ref,snr,spec,digest):
    name=common.label(regime,ref,snr)
    source=out/'observations'/f'{name}.npz'
    lock_path=out/'locks'/f'{regime}_rsr{ref:g}.lock';lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if source.exists():
            a=load(source)
            assert str(a['protocol_sha256'])==digest and len(a['z'])==spec['count']
            return a,source
        anchor_path=out/'anchors'/f'{regime}_rsr{ref:g}.npz'
        parent_path=parent/'anchors'/f'{regime}_rsr{ref:g}.npz'
        if not parent_path.exists():
            raise FileNotFoundError(f'Parent anchor must exist before extension: {parent_path}')
        original=load(parent_path)
        assert str(original['comparison_protocol_sha256'])==spec['parent_protocol_sha256']
        if anchor_path.exists():
            anchor=load(anchor_path)
            assert str(anchor['comparison_protocol_sha256'])==digest
            assert str(anchor['parent_anchor_sha256'])==sha(parent_path)
        else:
            anchor=study.make_anchor(spec['test_seed'],range(spec['count']),L,ref,truth=True,snrs=NEGATIVE_SNRS)
            keys=('g','s','b','unit_noise','paths','indices','local_indices','anchor_variance')
            for key in keys:
                np.testing.assert_array_equal(anchor[key],original[key],err_msg=f'Parent anchor mismatch:{regime}/{ref}/{key}')
            anchor['comparison_protocol_sha256']=np.array(digest)
            anchor['parent_anchor_sha256']=np.array(sha(parent_path))
            save(anchor_path,**anchor)
            write_json(anchor_path.with_suffix('.json'),dict(parent_anchor=str(parent_path),parent_sha256=sha(parent_path),
                extension_sha256=sha(anchor_path),bitwise_equal_keys=list(keys),passed=True))
        obs=study.observed(anchor,snr)
        a={key:value.numpy() for key,value in zip(('z','s','b','sigma2'),obs.args())}
        expected_variance=spec['K']*10.**(-snr/10.)
        np.testing.assert_allclose(a['sigma2'],expected_variance,atol=0,rtol=1e-14)
        reconstructed=np.abs(anchor['g']@a['s']+a['b']+np.sqrt(a['sigma2'])[:,None,None]*anchor['unit_noise'][...,:30])
        np.testing.assert_allclose(a['z'],reconstructed,atol=2e-13,rtol=2e-14)
        a.update(truth_g=anchor['g'],truth_energy=np.sum(abs(anchor['g'])**2,axis=(-2,-1)),
                 indices=anchor['indices'],local_indices=anchor['local_indices'],regime=np.array(regime),
                 rsr=np.array(ref),snr=np.array(snr),protocol_sha256=np.array(digest),
                 anchor_sha256=np.array(sha(anchor_path)),parent_anchor_sha256=np.array(sha(parent_path)))
        save(source,**a)
        return a,source


@torch.no_grad()
def replay_cell(out,name,a,source,digest,policy,engine):
    path=out/'replay'/f'{name}.npz'
    if common.check_cached(path,digest,source):
        return
    started=time.perf_counter();obs=common.as_observations(a)
    predictions=np.stack([common.old_method(obs,m,policy,engine).numpy() for m in REPLAY_METHODS])
    save(path,**common.result_arrays(predictions,REPLAY_METHODS,a,source,digest))
    write_json(path.with_suffix('.json'),dict(source_sha256=sha(path),batch_wall_seconds=time.perf_counter()-started,
        historical_parity='Not applicable: these SNRs were absent from the original test. Same frozen estimator code and parent physical anchors are verified.'))
    print('NEGATIVE REPLAY',name,f'{time.perf_counter()-started:.2f}s',flush=True)


def control_cell(out,name,a,source,spec,digest):
    for method in CONTROL_METHODS:
        path=out/'controls'/method/f'{name}.npz'
        if common.check_cached(path,digest,source):
            continue
        started=time.perf_counter()
        g,diag=estimate(a['z'],a['s'],a['b'],a['sigma2'],method,
            selection_steps=spec['selection_steps'],final_steps=spec['final_steps'],
            snapshots=tuple(spec['snapshots']),selection='rician')
        diag=dict(diag);snapshots=diag.pop('snapshots')
        names=[method]+[f'{method}_{n}' for n in spec['snapshots'] if n!=spec['final_steps']]
        predictions=[g]+[snapshots[n] for n in spec['snapshots'] if n!=spec['final_steps']]
        arrays=common.result_arrays(predictions,names,a,source,digest)
        arrays.update(rank=np.asarray(diag['rank']),amplitude_selected_rank=np.asarray(diag['amp_rank']))
        save(path,**arrays)
        write_json(path.with_suffix('.json'),dict(source_sha256=sha(path),diagnostics=diag,
                   batch_wall_seconds=time.perf_counter()-started,cell=name,method=method))
        print('NEGATIVE CONTROL',method,name,f'{time.perf_counter()-started:.2f}s',flush=True)


def ber_cell(out,name,a,source,digest):
    names,channels,hashes=common.combined_results(out,name,digest,source)
    names=['perfect_csi']+names;channels=np.concatenate((a['truth_g'][None],channels))
    path=out/'ber'/f'{name}.npz';ledger=path.with_suffix('.json')
    if path.exists():
        assert str(load(path)['protocol_sha256'])==digest
        assert json.loads(ledger.read_text())['prediction_hashes']==hashes
        return
    started=time.perf_counter();count=len(a['z']);reference=a['b'][...,:1]
    data=np.stack([data_for(a['truth_g'][i],reference[i],float(a['sigma2'][i]),str(a['regime']),
                           float(a['rsr']),int(a['local_indices'][i]))[0] for i in range(count)])
    bits=hypotheses(3)[1];errors=np.zeros((len(names),count,3),dtype=np.int64)
    reused,seen=[],{}
    for mi,method in enumerate(names):
        fingerprint=hashlib.sha256(channels[mi].tobytes()).hexdigest()
        if fingerprint in seen:
            previous=seen[fingerprint];np.testing.assert_array_equal(channels[mi],channels[previous])
            errors[mi]=errors[previous];reused.append(names[previous]);continue
        seen[fingerprint]=mi;reused.append('')
        for i in range(count):
            decoded=detect(data[i],channels[mi,i],reference[i],float(a['sigma2'][i]))
            errors[mi,i]=np.count_nonzero(decoded!=bits,axis=(0,2))
    save(path,method_names=np.array(names),errors_per_user=errors,bits_per_user=np.full((count,3),128,dtype=np.int64),
         duplicate_of=np.array(reused),indices=a['indices'],local_indices=a['local_indices'],
         protocol_sha256=np.array(digest),observation_sha256=np.array(sha(source)),regime=a['regime'],rsr=a['rsr'],snr=a['snr'])
    write_json(ledger,dict(prediction_hashes=hashes,source_sha256=sha(path),
        data_sha256=hashlib.sha256(data.tobytes()).hexdigest(),elapsed_seconds=time.perf_counter()-started,
        unique_detector_methods=len(seen),historical_parity='No historical negative-SNR BER exists.'))
    print('NEGATIVE BER',name,f'{time.perf_counter()-started:.2f}s',flush=True)


def score_extension(out,spec,digest):
    from .report import expanded
    data=[];hashes={};canonical=None
    for regime,L in spec['regimes']:
        for ref in spec['rsrs']:
            for snr in spec['snrs']:
                name=common.label(regime,ref,snr);source=out/'observations'/f'{name}.npz';a=load(source)
                names,predictions,source_hashes=common.combined_results(out,name,digest,source)
                if canonical is None:canonical=names
                assert names==canonical
                bp=out/'ber'/f'{name}.npz';ber=load(bp)
                assert str(ber['protocol_sha256'])==digest and str(ber['observation_sha256'])==sha(source)
                bn=list(map(str,ber['method_names']));counts=ber['errors_per_user'].sum(-1)
                data.append(dict(cell=name,regime=regime,rsr=float(ref),snr=float(snr),count=len(a['z']),
                    errors=np.sum(abs(predictions-a['truth_g'][None])**2,axis=(-2,-1)),energy=a['truth_energy'],
                    bits=np.stack([counts[bn.index(n)] for n in names]),perfect=counts[bn.index('perfect_csi')]))
                hashes.update(source_hashes);hashes[str(bp.relative_to(out))]=sha(bp)
    full_names=expanded(np.zeros((len(canonical),1)),canonical)[1]
    rng=np.random.default_rng(spec['bootstrap_seed']);B=spec['bootstrap_replicates'];rows=[]
    nboot=np.zeros((len(full_names),B));bboot=np.zeros_like(nboot)
    for regime,_ in spec['regimes']:
        for ref in spec['rsrs']:
            group=[d for d in data if d['regime']==regime and d['rsr']==ref];n=spec['count']
            weights=rng.multinomial(n,np.full(n,1/n),size=B).T.astype(float)
            for d in group:
                point,_=expanded(10*np.log10(np.maximum(d['errors'].sum(1),1e-300)/d['energy'].sum()),canonical)
                boot,_=expanded(10*np.log10(np.maximum(d['errors']@weights,1e-300)/(d['energy']@weights)[None]),canonical)
                bitpoint,_=expanded(d['bits'].mean(1)/384,canonical)
                bitboot,_=expanded(d['bits']@weights/(384*n),canonical)
                severe,_=expanded((d['errors']/d['energy'][None]>1).mean(1),canonical)
                values={name:dict(nmse_db=float(point[i]),ci95_db=np.quantile(boot[i],[.025,.975]).tolist(),
                    ber=float(bitpoint[i]),ber_ci95=np.quantile(bitboot[i],[.025,.975]).tolist(),severe_rate=float(severe[i]))
                    for i,name in enumerate(full_names)}
                values['perfect_csi']=dict(ber=float(d['perfect'].mean()/384))
                rows.append(dict(**{k:d[k] for k in ('cell','regime','rsr','snr','count')},methods=values))
                nboot+=boot/18;bboot+=bitboot/18
    pooled,_=expanded(sum(d['errors'].sum(1) for d in data)/sum(d['energy'].sum() for d in data),canonical)
    gdap=full_names.index('gdap');methods={};contrasts={}
    for i,name in enumerate(full_names):
        methods[name]=dict(mean_setting_nmse_db=float(np.mean([r['methods'][name]['nmse_db'] for r in rows])),
            ci95_db=np.quantile(nboot[i],[.025,.975]).tolist(),pooled_linear_nmse=float(pooled[i]),
            ber=float(np.mean([r['methods'][name]['ber'] for r in rows])),ber_ci95=np.quantile(bboot[i],[.025,.975]).tolist())
        contrasts[name]=dict(gain_over_gdap_db=float(np.mean([r['methods']['gdap']['nmse_db']-r['methods'][name]['nmse_db'] for r in rows])),
            ci95_db=np.quantile(nboot[gdap]-nboot[i],[.025,.975]).tolist(),
            ber_reduction_percentage_points=float(np.mean([100*(r['methods']['gdap']['ber']-r['methods'][name]['ber']) for r in rows])),
            ber_reduction_ci95_pp=np.quantile(100*(bboot[gdap]-bboot[i]),[.025,.975]).tolist())
    summary=dict(status='complete',protocol_sha256=digest,parent_protocol_sha256=spec['parent_protocol_sha256'],
        cells=rows,methods=full_names,regions={'negative':dict(cells=18,methods=methods,contrasts=contrasts)},
        independent_anchors=1152,condition_cases=2304,bootstrap=B,source_hashes=hashes,
        inference='Descriptive paired95% intervals on separately requested negative-SNR extension. Same anchors as parent; no additional independent channels and no change to original primary tests.')
    write_json(out/'negative_snr_summary.json',summary)
    with (out/'negative_snr_table.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['method','mean_setting_nmse_db','pooled_linear_nmse','ber','gain_over_gdap_db'])
        writer.writeheader()
        for name in full_names:
            writer.writerow(dict(method=name,**{k:methods[name][k] for k in ('mean_setting_nmse_db','pooled_linear_nmse','ber')},
                                 gain_over_gdap_db=contrasts[name]['gain_over_gdap_db']))
    return summary


def expanded_plots(out,parent,summary):
    from .report import LABELS,COLORS,STYLES,MAIN
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path=parent/'comparison_summary.json'
    original=json.loads(path.read_text())
    if original['status']!='complete' or len(original['cells'])!=153:
        raise ValueError('Expanded plots require complete original153-setting summary')
    if original['protocol_sha256']!=summary['parent_protocol_sha256']:
        raise ValueError('Parent summary/protocol mismatch')
    rows=original['cells']+summary['cells'];target=out/'figures';target.mkdir(exist_ok=True)
    assert len(rows)==171 and len({r['cell'] for r in rows})==171
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    ledger=[]
    for metric in ('nmse_db','ber'):
        for maximum,suffix in ((60,'full'),(20,'ordinary')):
            fig,axes=plt.subplots(1,3,figsize=(13.6,4.9),sharex=True,sharey=True)
            for ax,ref in zip(axes,(5.,12.,20.)):
                selected=[r for r in rows if r['rsr']==ref and r['snr']<=maximum]
                snrs=sorted({r['snr'] for r in selected})
                for method in MAIN:
                    values=np.array([np.mean([r['methods'][method][metric] for r in selected if r['snr']==s]) for s in snrs])
                    plotted=np.where(values>0,values,np.nan) if metric=='ber' else values
                    ax.plot(snrs,plotted,label=LABELS[method],color=COLORS[method],ls=STYLES[method],
                            marker='o' if method=='receiver_mean' else None,ms=3,lw=1.5)
                    ledger.append(dict(metric=metric,range=suffix,rsr=ref,method=method,snrs=snrs,values=values.tolist()))
                ax.axvspan(-10,0,color='#dddddd',alpha=.35,zorder=0)
                ax.axvline(0,color='#888888',lw=.7,ls=':')
                ax.set_title(f'RSR {ref:g} dB');ax.set_xlabel('SNR (dB)');ax.grid(True,alpha=.2)
                ax.set_xlim(-10,maximum);ax.set_xticks([-10,-5,0,5,10,15,20] if maximum==20 else [-10,0,20,40,60])
                if metric=='ber':ax.set_yscale('log')
            axes[0].set_ylabel('Mean condition-level NMSE (dB)' if metric=='nmse_db' else 'Bit error rate')
            fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.015))
            fig.text(.5,.018,'Shading marks the separately documented −10/−5 dB extension. The original 0–60 dB primary comparison is unchanged.\n'
                     'All methods share channels, pilots, reference and observations; frozen settings, no retraining.',ha='center',fontsize=9)
            fig.subplots_adjust(left=.065,right=.99,bottom=.22,top=.72,wspace=.18)
            stem=f'gdap_receiver_{"nmse" if metric=="nmse_db" else "ber"}_extended_{suffix}'
            for extension in ('png','pdf','svg'):fig.savefig(target/f'{stem}.{extension}',dpi=240)
            plt.close(fig)
    write_json(target/'extended_plot_values.json',dict(parent_summary_sha256=sha(path),negative_summary_sha256=sha(out/'negative_snr_summary.json'),
        values=ledger,zero_ber='Zero observations omitted on log axis with line gaps; exact values retained here.',
        no_new_pooled_primary_statistics=True))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('freeze','observations','run','report'),required=True)
    parser.add_argument('--out',type=Path,default=DEFAULT_EXTENSION)
    parser.add_argument('--parent',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--reference',type=float,choices=(5.,12.,20.))
    parser.add_argument('--regime',choices=('L2','L4','random3to7'))
    parser.add_argument('--snr',type=float,choices=NEGATIVE_SNRS)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    spec,digest=freeze(args.out,args.parent)
    if args.stage=='freeze':
        print('NEGATIVE FROZEN',digest,flush=True);return
    if args.stage=='report':
        summary=score_extension(args.out,spec,digest);expanded_plots(args.out,args.parent,summary)
        print('NEGATIVE REPORT complete',flush=True);return
    _,policy=verify_archive();engine=study.engine() if args.stage=='run' else None
    for regime,L,ref,snr in selected_cells(spec,args):
        a,source=observations(args.out,args.parent,regime,L,ref,snr,spec,digest)
        name=common.label(regime,ref,snr)
        if args.stage=='observations':
            print('NEGATIVE OBSERVATIONS VERIFIED',name,flush=True);continue
        replay_cell(args.out,name,a,source,digest,policy,engine)
        control_cell(args.out,name,a,source,spec,digest)
        ber_cell(args.out,name,a,source,digest)
    write_json(args.out/f'status_{args.stage}_rsr{args.reference}_regime{args.regime}_snr{args.snr}.json',
        dict(completed=True,protocol_sha256=digest,cells=[common.label(r,ref,snr) for r,L,ref,snr in selected_cells(spec,args)],
             stage=args.stage,completed_unix=time.time()))


if __name__=='__main__':main()
