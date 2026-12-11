"""Independent raw-data, pairing and figure audit of the negative-SNR extension.

No estimator is rerun. Error numerators and all point estimates are recomputed;
shared data observations are rebuilt independently, and one deterministic
anchor per cell is independently decoded for every method as a BER spot check.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import i0e

from .audit import (read_json,read_npz,digest,write_json,require,close,equal,
                    cell_label,data_observation_hash)
from .protocol import ROOT,DEFAULT_OUT

DEFAULT_NEGATIVE=ROOT/'results/gdap_negative_snr_20261102'


def decode_spot(obs,channel,regime,reference,protocol,index):
    """Independent64-hypothesis likelihood transcription on a fixed anchor."""
    pairs=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=np.uint8)
    alphabet=((1-2*pairs[:,0].astype(float))+1j*(1-2*pairs[:,1].astype(float)))/np.sqrt(2)
    symbol_ids=np.array(list(product(range(4),repeat=3)),dtype=int)
    symbols=alphabet[symbol_ids];bits=pairs[symbol_ids]
    rng=np.random.default_rng(np.random.SeedSequence([protocol['data_seed'],
        [r for r,_ in protocol['regimes']].index(regime),protocol['rsrs'].index(reference),int(obs['local_indices'][index])]))
    noise=(rng.standard_normal((32,64))+1j*rng.standard_normal((32,64)))/np.sqrt(2)
    variance=float(obs['sigma2'][index]);b=obs['b'][index,:,:1]
    data=np.abs(obs['truth_g'][index]@symbols.T+b+np.sqrt(variance)*noise)
    amplitude=np.abs(channel@symbols.T+b).T
    z=data.T[:,None,:];a=amplitude[None]
    loss=((z-a)**2/variance-np.log(i0e(2*z*a/variance))).sum(-1)
    decoded=bits[loss.argmin(-1)]
    return np.count_nonzero(decoded!=bits,axis=(0,2))


def audit(out,parent):
    started=time.time();checks={};hashed={};rows=[];cell_checks=[];failure_counts={};summary_sources={}
    def sha(path):
        path=Path(path);key=str(path.resolve())
        if key not in hashed:hashed[key]=digest(path)
        return hashed[key]
    sha(ROOT/'gdap_comparison/audit.py')
    spec=read_json(out/'protocol.json');protocol_hash=sha(out/'protocol.json')
    parent_spec=read_json(parent/'protocol.json');parent_hash=sha(parent/'protocol.json')
    require(spec['parent_protocol_sha256']==parent_hash,'Parent protocol changed')
    require(spec['extension_source_sha256']==sha(ROOT/'gdap_comparison/extension.py'),'Frozen extension source changed')
    require((spec['N'],spec['K'],spec['P'],spec['count'])==(32,3,30,128),'Extension problem dimensions changed')
    require(spec['snrs']==[-10.,-5.],'Unexpected negative-SNR grid')
    for key in ('rsrs','regimes','seeds','selection_steps','final_steps','snapshots','replay_methods','control_methods','groups','test_seed','data_seed'):
        require(spec[key]==parent_spec[key],f'Parent setting mismatch:{key}')
    for key in ('parent_implementation_hashes','checkpoint_hashes','source_hashes'):
        comparison_key='implementation_hashes' if key=='parent_implementation_hashes' else key
        require(spec[key]==parent_spec[comparison_key],f'Frozen hash inventory mismatch:{key}')
        for name,expected in spec[key].items():require(sha(ROOT/name)==expected,f'Frozen file changed:{name}')
    archive=ROOT/'results/tcom_reliability_20261021'
    for filename,field in [('protocol.json','archived_protocol_sha256'),('policy.json','archived_policy_sha256'),('nmse_summary.json','archived_summary_sha256')]:
        require(sha(archive/filename)==parent_spec[field],f'Inherited archived source changed:{filename}')
    policy=read_json(archive/'policy.json')
    require(policy['protocol_sha256']==sha(archive/'protocol.json'),'Inherited policy protocol')
    for name,expected in policy['selection_evidence'].items():require(sha(archive/name)==expected,f'Inherited selection evidence changed:{name}')
    checks['frozen_sources']=dict(passed=True,parent_protocol_sha256=parent_hash)
    cells=[(r,float(ref),float(snr)) for r,_ in spec['regimes'] for ref in spec['rsrs'] for snr in spec['snrs']]
    stems={cell_label(*c) for c in cells};require(len(stems)==18,'Negative cell count')
    for folder in ['observations','replay','ber']+[f'controls/{m}' for m in spec['control_methods']]:
        actual={p.stem for p in (out/folder).glob('*.npz')}
        require(actual==stems,f'Incomplete/unexpected inventory:{folder}:missing{sorted(stems-actual)},extra{sorted(actual-stems)}')
    require(len(list((out/'anchors').glob('*.npz')))==9,'Expected nine negative-SNR anchor groups')
    checks['complete_inventory']=dict(passed=True,cells=18,anchors=9,condition_cases=2304)
    raw_names=list(spec['replay_methods'])+[name for m in spec['control_methods'] for name in [m]+[f'{m}_{s}' for s in spec['snapshots'] if s!=spec['final_steps']]]
    all_names=raw_names+list(spec['groups']);require(len(raw_names)==16,'Unexpected method/snapshot count')
    anchors={}
    for regime,ref,snr in cells:
        name=cell_label(regime,ref,snr);op=out/'observations'/f'{name}.npz';obs=read_npz(op)
        observation_hash=sha(op);count=spec['count'];anchor_name=f'{regime}_rsr{ref:g}'
        ap=out/'anchors'/f'{anchor_name}.npz';pp=parent/'anchors'/f'{anchor_name}.npz'
        if anchor_name not in anchors:
            a,p=read_npz(ap),read_npz(pp)
            require(str(a['comparison_protocol_sha256'])==protocol_hash,'Extension anchor protocol')
            require(str(p['comparison_protocol_sha256'])==parent_hash,'Parent anchor protocol')
            require(str(a['parent_anchor_sha256'])==sha(pp),'Parent anchor binding')
            for key in ('g','s','b','unit_noise','paths','indices','local_indices','anchor_variance'):
                equal(a[key],p[key],f'Parent bitwise pairing:{anchor_name}/{key}')
            ledger=read_json(ap.with_suffix('.json'))
            sha(ap.with_suffix('.json'))
            require(ledger['passed'] and ledger['parent_sha256']==sha(pp) and ledger['extension_sha256']==sha(ap),'Anchor pairing ledger mismatch')
            anchors[anchor_name]=a
        anchor=anchors[anchor_name]
        require(str(obs['protocol_sha256'])==protocol_hash and str(obs['anchor_sha256'])==sha(ap),'Observation provenance')
        require(str(obs['parent_anchor_sha256'])==sha(pp),'Observation parent anchor binding')
        require((str(obs['regime']),float(obs['rsr']),float(obs['snr']))==(regime,ref,snr),'Observation cell metadata')
        require(obs['z'].shape==(count,32,30) and obs['s'].shape==(count,3,30) and obs['b'].shape==obs['z'].shape,'Observation dimensions')
        require(obs['z'].dtype==np.float64 and obs['s'].dtype==obs['b'].dtype==np.complex128,'Observation precision')
        for key in ('z','s','b','sigma2','truth_g','truth_energy'):
            require(np.isfinite(obs[key]).all(),f'Nonfinite observation:{name}/{key}')
        require(np.all(obs['z']>=0) and np.all(obs['sigma2']>0),'Invalid magnitude/variance')
        equal(obs['local_indices'],np.arange(count),'Local indices')
        equal(obs['indices'],np.arange(count)+{'L2':100000,'L4':200000,'random3to7':0}[regime],'Physical indices')
        equal(obs['truth_g'],anchor['g'],'Channel pairing')
        for key in ('s','b'):equal(obs[key],anchor[key][...,:30],f'Pilot/reference pairing:{key}')
        index=np.flatnonzero(anchor['snrs']==snr);require(len(index)==1,'Anchor SNR')
        equal(obs['z'],anchor['z_by_snr'][index[0],...,:30],'Stored magnitude pairing')
        close(obs['sigma2'],3*10**(-snr/10),'Negative-SNR variance',atol=0,rtol=1e-13)
        rebuilt=np.abs(obs['truth_g']@obs['s']+obs['b']+np.sqrt(obs['sigma2'])[:,None,None]*anchor['unit_noise'][...,:30])
        close(rebuilt,obs['z'],'Noise/reference placement',atol=2e-12,rtol=2e-12)
        energy=np.sum(abs(obs['truth_g'])**2,axis=(-2,-1));equal(energy,obs['truth_energy'],'Energy denominator')
        require(np.all(energy>0),'Zero channel energy')
        files=[('replay',out/'replay'/f'{name}.npz',list(spec['replay_methods']))]
        files.extend((m,out/'controls'/m/f'{name}.npz',[m]+[f'{m}_{s}' for s in spec['snapshots'] if s!=spec['final_steps']]) for m in spec['control_methods'])
        predictions={};values={};prediction_hashes={}
        for family,path,names in files:
            saved=read_npz(path);ledger=read_json(path.with_suffix('.json'))
            sha(path.with_suffix('.json'))
            equal(saved['method_names'],names,f'Method order:{family}')
            require(saved['estimates'].shape==(len(names),count,32,3) and saved['estimates'].dtype==np.complex128,'Estimate dimensions/precision')
            require(np.isfinite(saved['estimates']).all(),'Nonfinite estimate')
            require(str(saved['protocol_sha256'])==protocol_hash and str(saved['observation_sha256'])==observation_hash,'Estimator observation binding')
            require((str(saved['regime']),float(saved['rsr']),float(saved['snr']))==(regime,ref,snr),'Estimator metadata')
            for key in ('indices','local_indices','truth_energy'):equal(saved[key],obs[key],f'Estimator pairing:{key}')
            errors=np.sum(abs(saved['estimates']-obs['truth_g'][None])**2,axis=(-2,-1))
            require(np.isfinite(errors).all() and np.isfinite(saved['errors']).all(),'Nonfinite channel errors')
            close(errors,saved['errors'],'Raw squared-error computation',atol=1e-12,rtol=1e-12)
            require(ledger['source_sha256']==sha(path),'Prediction ledger hash')
            prediction_hashes[str(path.relative_to(out))]=sha(path)
            for mi,method in enumerate(names):
                predictions[method]=saved['estimates'][mi]
                values[method]=dict(nmse_db=float(10*np.log10(max(errors[mi].sum(),1e-300)/energy.sum())),
                    severe_rate=float(np.mean(errors[mi]/energy>1)),error_sum=float(errors[mi].sum()),energy_sum=float(energy.sum()))
            if family!='replay':
                d=ledger['diagnostics'];require(d['method']==family and d['selection']=='rician','Control method/selection')
                require(d['selection_steps']==25 and d['final_steps']==100 and d['computed_steps']==200,'Control iteration budgets')
                equal(d['fit_columns'],np.arange(21),'Fitting pilot split');equal(d['validation_columns'],np.arange(21,30),'Validation split')
                ranks=np.asarray(d['rank']);scores=np.asarray(d['scores']);amplitude=np.asarray(d['amplitude_scores'])
                require(scores.shape==amplitude.shape==(count,16) and np.isfinite(scores).all() and np.isfinite(amplitude).all(),'Rank score matrix')
                equal(ranks,1+scores.argmin(1),'Selected Rician rank');equal(d['amp_rank'],1+amplitude.argmin(1),'Amplitude diagnostic rank')
                equal(saved['rank'],ranks,'Saved rank');equal(saved['amplitude_selected_rank'],d['amp_rank'],'Saved amplitude rank')
                equal(d['iterations'],np.full(count,200),'Refit counts');equal(d['selection_iterations_per_world'],np.full(count,400),'Candidate counts')
                equal(d['total_update_count'],np.full(count,600),'Total updates')
                for key in ('line_search_failures','objective_evaluations','total_update_count'):
                    x=np.asarray(d[key]);require(x.shape==(count,) and np.all(x>=0) and np.all(x==np.floor(x)),f'Invalid control counter:{key}')
                failure_counts[family]=failure_counts.get(family,0)+int(np.sum(d['line_search_failures']))
        bp=out/'ber'/f'{name}.npz';ber=read_npz(bp);ledger=read_json(bp.with_suffix('.json'));ber_names=['perfect_csi']+raw_names
        sha(bp.with_suffix('.json'))
        equal(ber['method_names'],ber_names,'BER method order')
        require(str(ber['protocol_sha256'])==protocol_hash and str(ber['observation_sha256'])==observation_hash,'BER observation binding')
        require((str(ber['regime']),float(ber['rsr']),float(ber['snr']))==(regime,ref,snr),'BER metadata')
        require(ledger['prediction_hashes']==prediction_hashes and ledger['source_sha256']==sha(bp),'BER prediction binding')
        summary_sources.update(prediction_hashes);summary_sources[str(bp.relative_to(out))]=sha(bp)
        require(ledger['data_sha256']==data_observation_hash(obs,regime,ref,spec),'Shared BER data hash')
        for key in ('indices','local_indices'):equal(ber[key],obs[key],f'BER pairing:{key}')
        equal(ber['bits_per_user'],np.full((count,3),128),'BER denominators')
        errors=ber['errors_per_user'];require(errors.shape==(len(ber_names),count,3),'BER count dimensions')
        require(np.issubdtype(errors.dtype,np.integer) and np.all((errors>=0)&(errors<=128)),'BER count validity')
        predictions['perfect_csi']=obs['truth_g'];spot=int(hashlib.sha256(name.encode()).hexdigest()[:8],16)%count
        for mi,method in enumerate(ber_names):
            values.setdefault(method,{})['ber']=float(errors[mi].sum()/(count*384))
            duplicate=str(ber['duplicate_of'][mi])
            if duplicate:
                require(duplicate in ber_names[:mi],'BER reuse ordering')
                equal(predictions[method],predictions[duplicate],'BER reuse requires identical channels')
                equal(errors[mi],errors[ber_names.index(duplicate)],'BER reuse count equality')
            equal(errors[mi,spot],decode_spot(obs,predictions[method][spot],regime,ref,spec,spot),f'Independent BER spot check:{method}')
        for group,members in spec['groups'].items():
            values[group]={key:float(np.mean([values[m][key] for m in members])) for key in ('nmse_db','ber','severe_rate','error_sum','energy_sum')}
        rows.append(dict(cell=name,regime=regime,rsr=ref,snr=snr,count=count,methods=values))
        cell_checks.append(dict(cell=name,passed=True,methods=len(raw_names),ber_spot_index=spot,ber_spot_methods=len(ber_names),
                               observation_sha256=observation_hash))
    checks['raw_results']=dict(passed=True,cells=18,independent_ber_spot_decodes=18*17,solver_failures_retained=failure_counts)
    summary=read_json(out/'negative_snr_summary.json')
    require(summary['status']=='complete' and summary['protocol_sha256']==protocol_hash and summary['parent_protocol_sha256']==parent_hash,'Negative summary provenance')
    require(summary['independent_anchors']==1152 and summary['condition_cases']==2304 and summary['bootstrap']==20000,'Negative summary counts')
    equal(summary['methods'],all_names,'Summary method order');lookup={r['cell']:r for r in summary['cells']};require(set(lookup)==stems,'Summary cell inventory')
    for row in rows:
        recorded=lookup[row['cell']]
        require((recorded['regime'],recorded['rsr'],recorded['snr'],recorded['count'])==(row['regime'],row['rsr'],row['snr'],128),'Summary cell metadata')
        for method,v in row['methods'].items():
            for metric in ('nmse_db','ber','severe_rate'):
                if metric in v:close(recorded['methods'][method][metric],v[metric],f'Summary point:{row["cell"]}/{method}/{metric}',atol=1e-10,rtol=1e-12)
            if method!='perfect_csi':
                for key in ('ci95_db','ber_ci95'):
                    interval=np.asarray(recorded['methods'][method][key],dtype=float)
                    require(interval.shape==(2,) and np.isfinite(interval).all() and interval[0]<=interval[1],'Invalid descriptive cell interval')
    block=summary['regions']['negative'];require(block['cells']==18,'Negative scope')
    for method in all_names:
        v=block['methods'][method];c=block['contrasts'][method]
        close(v['mean_setting_nmse_db'],np.mean([r['methods'][method]['nmse_db'] for r in rows]),'Aggregate negative NMSE')
        close(v['ber'],np.mean([r['methods'][method]['ber'] for r in rows]),'Aggregate negative BER')
        close(v['pooled_linear_nmse'],sum(r['methods'][method]['error_sum'] for r in rows)/sum(r['methods'][method]['energy_sum'] for r in rows),'Pooled negative NMSE')
        close(c['gain_over_gdap_db'],np.mean([r['methods']['gdap']['nmse_db']-r['methods'][method]['nmse_db'] for r in rows]),'Negative paired gain')
        close(c['ber_reduction_percentage_points'],np.mean([100*(r['methods']['gdap']['ber']-r['methods'][method]['ber']) for r in rows]),'Negative paired BER')
        require(not any('familywise' in key for key in c),'Extension must not relabel original primary tests')
        for container,keys in ((v,('ci95_db','ber_ci95')),(c,('ci95_db','ber_reduction_ci95_pp'))):
            for key in keys:
                interval=np.asarray(container[key],dtype=float)
                require(interval.shape==(2,) and np.isfinite(interval).all() and interval[0]<=interval[1],'Invalid descriptive aggregate interval')
    require(summary['source_hashes']==summary_sources,'Summary complete source hash inventory')
    for relative,expected in summary['source_hashes'].items():require(sha(out/relative)==expected,f'Summary source changed:{relative}')
    with (out/'negative_snr_table.csv').open(newline='') as stream:
        table=list(csv.DictReader(stream));require({r['method'] for r in table}==set(all_names),'CSV method inventory')
        for record in table:
            method=record['method']
            for metric in ('mean_setting_nmse_db','pooled_linear_nmse','ber'):close(float(record[metric]),block['methods'][method][metric],f'CSV:{metric}')
            close(float(record['gain_over_gdap_db']),block['contrasts'][method]['gain_over_gdap_db'],'CSV gain')
    sha(out/'negative_snr_table.csv')
    checks['reported_values']=dict(passed=True,cells=18,summary_sha256=sha(out/'negative_snr_summary.json'),
        note='Point values independently recomputed; paired bootstrap source reviewed, not rerun by audit.')
    checks['expanded_figures']=inspect_figures(out,parent,rows,sha)
    result=dict(passed=True,protocol_sha256=protocol_hash,parent_protocol_sha256=parent_hash,cells_expected=18,cells_passed=18,
        checks=checks,cells=cell_checks,no_cases_omitted=True,solver_failure_counts=failure_counts,
        audit_source_sha256=digest(__file__),started_unix=started,finished_unix=time.time(),checked_file_sha256=hashed)
    write_json(out/'audit_negative.json',result)
    return result


def inspect_figures(out,parent,negative_rows,sha):
    from . import extended_figures as plots
    import matplotlib.pyplot as plt
    parent_audit=read_json(parent/'audit.json')
    require(parent_audit['cells_passed']==153 and parent_audit['checks']['reported_values']['passed'],'Parent raw/report audit must pass before extended export')
    require(parent_audit['checks']['reported_values']['summary_sha256']==sha(parent/'comparison_summary.json'),'Audited parent summary changed')
    require(parent_audit['checks']['reported_values']['independent_curve_values_sha256']==sha(parent/'audit_curve_values.json'),'Audited parent curves changed')
    audited=read_json(parent/'audit_curve_values.json');parent_hash=sha(parent/'protocol.json')
    require(audited['protocol_sha256']==parent_hash,'Parent audited curves protocol')
    parent_summary=read_json(parent/'comparison_summary.json');rows=parent_summary['cells']+negative_rows
    ledger=read_json(out/'figures/extended_plot_values.json')
    require(ledger['parent_summary_sha256']==sha(parent/'comparison_summary.json'),'Figure parent summary hash')
    require(ledger['negative_summary_sha256']==sha(out/'negative_snr_summary.json'),'Figure negative summary hash')
    require(ledger['report_source_sha256']==sha(ROOT/'gdap_comparison/extended_figures.py'),'Figure renderer changed')
    require(ledger['parent_report_source_sha256']==sha(ROOT/'gdap_comparison/report.py'),'Figure style/labels source changed')
    require(ledger['no_new_pooled_primary_statistics'] is True and ledger['zero_display_floor']==plots.ZERO_FLOOR,'Figure statistical/zero convention')
    recorded={(r['metric'],r['range'],r['rsr'],r['method']):r for r in ledger['values']}
    require(len(recorded)==len(ledger['values'])==90,'Expanded figure line inventory')
    count=zero_count=0
    for metric in ('nmse_db','ber'):
        for maximum,suffix in ((60,'full'),(20,'ordinary')):
            figure,_=plots.build_figure(rows,metric,maximum)
            for axis,ref in zip(figure.axes,(5.,12.,20.)):
                methods=plots.MAIN+(['perfect_csi'] if metric=='ber' else [])
                lines={line.get_gid().split(':',1)[1]:line for line in axis.lines if (line.get_gid() or '').startswith('curve:')}
                markers={artist.get_gid().split(':',1)[1]:artist for artist in axis.collections if (artist.get_gid() or '').startswith('zeros:')}
                require(set(lines)==set(methods),'Plot artist method inventory')
                snrs=sorted(s for s in [-10.,-5.]+audited['snrs'] if s<=maximum)
                for method in methods:
                    expected=[]
                    for snr in snrs:
                        if snr<0:
                            values=[r['methods'][method][metric] for r in negative_rows if r['rsr']==ref and r['snr']==snr]
                            require(len(values)==3,'Negative plot path grouping');expected.append(float(np.mean(values)))
                        else:
                            expected.append(audited['values'][f'{method}/rsr{ref:g}/{metric}'][audited['snrs'].index(snr)])
                    expected=np.asarray(expected);entry=recorded[(metric,suffix,ref,method)]
                    equal(entry['snrs'],snrs,'Plot ledger SNRs');close(entry['values'],expected,'Plot ledger raw values',atol=1e-10,rtol=1e-12)
                    line=lines[method];equal(line.get_xdata(),snrs,'Plot artist SNRs')
                    require(line.get_label()==plots.LABELS[method],'Plot legend labels')
                    if metric=='ber':
                        plotted=np.asarray(line.get_ydata());equal(np.isnan(plotted),expected==0,'ZeroBER line gaps')
                        close(np.nan_to_num(plotted),expected,'BER artist values',atol=1e-14,rtol=1e-12)
                        zeros=np.asarray(snrs)[expected==0];equal(entry['zero_snrs'],zeros,'ZeroBER ledger positions')
                        require(entry['zero_display_floor']==plots.ZERO_FLOOR,'ZeroBER ledger floor')
                        if len(zeros):
                            require(method in markers,'Missing observed-zero triangle')
                            offsets=np.asarray(markers[method].get_offsets());equal(offsets[:,0],zeros,'ZeroBER marker SNRs')
                            equal(offsets[:,1],np.full(len(zeros),plots.ZERO_FLOOR),'ZeroBER display floor')
                            zero_count+=len(zeros)
                        else:require(method not in markers,'Spurious zeroBER markers')
                    else:close(line.get_ydata(),expected,'NMSE artist values',atol=1e-10,rtol=1e-12)
                    count+=1
            plt.close(figure)
    for name,expected in ledger['generated_hashes'].items():
        path=out/'figures'/name;require(path.is_file() and path.stat().st_size>0 and sha(path)==expected,f'Export figure hash:{name}')
    expected_files={f'gdap_receiver_{metric}_extended_{scope}.{ext}' for metric in ('nmse','ber') for scope in ('full','ordinary') for ext in ('png','pdf','svg')}
    require(set(ledger['generated_hashes'])==expected_files,'Expected four figures in three formats')
    return dict(passed=True,lines=count,zero_markers=zero_count,files=12,
        ledger_sha256=sha(out/'figures/extended_plot_values.json'),parent_audit_sha256=sha(parent/'audit.json'),
        note='Actual plot artists rebuilt in memory and compared to independently scored negative results plus independently audited parent curves.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT_NEGATIVE)
    parser.add_argument('--parent',type=Path,default=DEFAULT_OUT);args=parser.parse_args()
    try:result=audit(args.out,args.parent)
    except Exception as error:
        result=dict(passed=False,error=f'{type(error).__name__}: {error}',audit_source_sha256=digest(__file__))
        write_json(args.out/'audit_negative.json',result)
        print(json.dumps(result));raise SystemExit(1)
    print(json.dumps(dict(passed=True,cells_passed=result['cells_passed'],audit=str(args.out/'audit_negative.json'))))


if __name__=='__main__':main()
