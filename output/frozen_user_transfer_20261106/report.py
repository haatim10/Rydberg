"""Summarize frozen user transfer with paired, block-stratified uncertainty."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
SPEC=json.loads((OUT/'protocol.json').read_text())
KS=SPEC['users'];SNRS=np.array(SPEC['snr_db']);REFS=SPEC['reference_db'];REGIMES=SPEC['path_regimes'];R=SPEC['bootstrap_replicates']
def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def interval(x):return np.quantile(x,[.025,.975],axis=-1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    rows=[];setting_rows=[];fit_rows=[];plot={};diagnostics=[];source={}
    for k in KS:
        assert (OUT/f'completed_K{k}.json').exists()
        arrays=[];metadata=[]
        for ref in REFS:
            for regime,L in REGIMES:
                p=OUT/'raw'/f'K{k}_{regime}_rsr{ref:g}.npz'
                a=dict(np.load(p));arrays.append(a);metadata.append((ref,regime));source[p.name]=sha(p)
                assert a['errors'].shape==(6,4,128) and np.isfinite(a['errors']).all()
                np.testing.assert_allclose(np.sum(abs(a['snapshot_estimates']-a['truth_g'][None,None,:2])**2,axis=(-2,-1)),a['errors'][:,:,:2],rtol=1e-12,atol=1e-12)
                assert np.all(a['pilot_gram_condition']<1e8)
                diagnostics.append(dict(K=k,rsr_db=ref,regime=regime,pilot_condition_median=float(np.median(a['pilot_gram_condition'])),pilot_condition_max=float(np.max(a['pilot_gram_condition'])),mean_path_count=float(a['paths'].mean())))
        e=np.stack([a['errors'] for a in arrays],axis=2) # SNR, method, block, anchor
        energy=np.stack([a['truth_energy'] for a in arrays])
        db=10*np.log10(e.sum(-1)/energy.sum(-1)[None,None,:])
        point_learned=db[:,:3].mean((1,2));point_sparse=db[:,3].mean(1)
        weights=np.stack([np.random.default_rng(np.random.SeedSequence([SPEC['bootstrap_seed'],k,b])).multinomial(128,np.full(128,1/128),size=R).T for b in range(9)])
        be=np.einsum('smbi,bir->smbr',e,weights,optimize=True)
        bden=np.einsum('bi,bir->br',energy,weights,optimize=True)
        bdb=10*np.log10(be/bden[None,None])
        bl=bdb[:,:3].mean((1,2));bs=bdb[:,3].mean(1);gain=point_sparse-point_learned
        gl,gu=interval(bs-bl);ll,lu=interval(bl);sl,su=interval(bs)
        plot[k]=dict(learned=point_learned,sparse=point_sparse,ll=ll,lu=lu,sl=sl,su=su,gain=gain,gain_lo=gl,gain_hi=gu)
        for si,snr in enumerate(SNRS):
            pooled_l=10*np.log10(e[si,:3].sum((1,2)).mean()/energy.sum())
            pooled_s=10*np.log10(e[si,3].sum()/energy.sum())
            ratios=e[si]/energy[None]
            rows.append(dict(K=k,snr_db=snr,learned_nmse_db=float(point_learned[si]),learned_ci_low=float(ll[si]),learned_ci_high=float(lu[si]),sparse_nmse_db=float(point_sparse[si]),sparse_ci_low=float(sl[si]),sparse_ci_high=float(su[si]),learned_gain_db=float(gain[si]),gain_ci_low=float(gl[si]),gain_ci_high=float(gu[si]),learned_pooled_nmse_db=float(pooled_l),sparse_pooled_nmse_db=float(pooled_s),learned_fraction_nmse_gt1=float((ratios[:3]>1).mean()),sparse_fraction_nmse_gt1=float((ratios[3]>1).mean()),physical_anchors=1152))
            for mi,fit in enumerate(SPEC['fits']):fit_rows.append(dict(K=k,snr_db=snr,fit_seed=fit,mean_setting_nmse_db=float(db[si,mi].mean())))
            for bi,(ref,regime) in enumerate(metadata):
                difference=bdb[si,3,bi]-bdb[si,:3,bi].mean(0);lo,hi=interval(difference)
                setting_rows.append(dict(K=k,snr_db=snr,rsr_db=ref,regime=regime,learned_nmse_db=float(db[si,:3,bi].mean()),sparse_nmse_db=float(db[si,3,bi]),learned_gain_db=float(db[si,3,bi]-db[si,:3,bi].mean()),gain_ci_low=float(lo),gain_ci_high=float(hi)))
    write_csv('summary.csv',rows);write_csv('by_setting.csv',setting_rows);write_csv('individual_fits.csv',fit_rows);write_csv('simulation_diagnostics.csv',diagnostics)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,'axes.labelsize':12,'figure.dpi':150,'savefig.dpi':180,'axes.spines.top':False,'axes.spines.right':False})
    colors={'learned':'#173f69','sparse':'#029f79'}
    fig,axes=plt.subplots(2,2,figsize=(11.8,8),sharex=True,sharey=True)
    for ax,k in zip(axes.flat,KS):
        d=plot[k]
        for method,marker,lo,hi,label in [('learned','o','ll','lu','Frozen learned core'),('sparse','s','sl','su','Sparse EM (frozen settings)')]:
            ax.plot(SNRS,d[method],marker=marker,color=colors[method],lw=2,label=label)
            ax.fill_between(SNRS,d[lo],d[hi],color=colors[method],alpha=.12)
        ax.set_title(f'{k} users'+(' (training configuration)' if k==3 else ' (no retraining)'))
        ax.set_xticks(SNRS);ax.grid(alpha=.2);ax.set_xlabel('SNR (dB)');ax.set_ylabel('Channel NMSE (dB; lower is better)')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=2,frameon=False)
    fig.suptitle('User-count transfer with 32 antennas and 30 pilots',fontsize=17,y=.995)
    fig.text(.5,.015,'Mean dB score across 3 reference strengths and 3 path regimes; 1,152 fresh anchors per user count.\nShading: pointwise 95% bootstrap intervals. Three frozen fits scored separately; no ensemble or recovery.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.915))
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'user_transfer_nmse.{ext}',bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.5,5.5))
    palette=['#777777','#2572b2','#d65b21','#7d3b91']
    for k,color in zip(KS,palette):
        d=plot[k];ax.plot(SNRS,d['gain'],marker='o',label=f'{k} users',color=color,lw=2)
        ax.fill_between(SNRS,d['gain_lo'],d['gain_hi'],color=color,alpha=.12)
    ax.axhline(0,color='#333333',lw=1);ax.set_xticks(SNRS);ax.grid(alpha=.18)
    ax.set_xlabel('SNR (dB)');ax.set_ylabel('Sparse EM NMSE − learned NMSE (dB)')
    ax.set_title('Positive: learned core has lower error; negative: Sparse EM has lower error')
    ax.legend(ncol=4,frameon=False,loc='best')
    fig.text(.5,.012,'Identical observations within each comparison. Pointwise paired 95% intervals, conditional on frozen models.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,1))
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'user_transfer_gain.{ext}',bbox_inches='tight')
    plt.close(fig)
    # Reference-specific panels expose changes hidden by the main average.
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True)
    for ax,ref in zip(axes,REFS):
        for k,color in zip(KS,palette):
            vals=[np.mean([r['learned_gain_db'] for r in setting_rows if r['K']==k and r['rsr_db']==ref and r['snr_db']==s]) for s in SNRS]
            ax.plot(SNRS,vals,marker='o',color=color,label=f'{k} users')
        ax.axhline(0,color='#333333',lw=1);ax.set_title(f'Reference strength {ref:g} dB');ax.set_xticks(SNRS);ax.grid(alpha=.18);ax.set_xlabel('SNR (dB)')
    axes[0].set_ylabel('Sparse EM NMSE − learned NMSE (dB)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.95))
    fig.suptitle('Transfer depends on reference strength',y=1.02,fontsize=16)
    fig.tight_layout(rect=(0,0,1,.87))
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'user_transfer_by_reference.{ext}',bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.6),sharex=True,sharey=True)
    for ax,k in zip(axes.flat,KS):
        for fit,color in zip(SPEC['fits'],['#173f69','#b8531e','#018d73']):
            vals=[plot[k]['sparse'][si]-next(r['mean_setting_nmse_db'] for r in fit_rows if r['K']==k and r['snr_db']==snr and r['fit_seed']==fit) for si,snr in enumerate(SNRS)]
            ax.plot(SNRS,vals,color=color,marker='o',lw=1.8,label=f'Frozen fit {fit}')
        ax.axhline(0,color='#333333',lw=1);ax.set_title(f'{k} users');ax.grid(alpha=.18);ax.set_xticks(SNRS)
        ax.set_xlabel('SNR (dB)');ax.set_ylabel('Sparse EM NMSE − fit NMSE (dB)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.96))
    fig.suptitle('Each frozen fit evaluated separately: positive means learned is better',y=1,fontsize=16)
    fig.tight_layout(rect=(0,0,1,.91))
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'user_transfer_individual_fits.{ext}',bbox_inches='tight')
    plt.close(fig)
    evidence=dict(status='complete',rows=rows,raw_sha256=source,protocol_sha256=sha(OUT/'protocol.json'),report_sha256=sha(__file__),physical_anchors=4608,observation_cases=27648,learned_fit_calls=82944,sparse_calls=27648,nonfinite_outputs=0,notes=['Pointwise descriptive intervals, no multiplicity correction.','No retrained target-K comparator.','Thirty pilots fixed: higherK changes pilot support and reference/total-signal ratio.'])
    (OUT/'summary.json').write_text(json.dumps(evidence,indent=2)+'\n')
    lines=['FROZEN LEARNED-CORE USER TRANSFER','', 'No retraining or hyperparameter selection. 32 antennas,30 pilots; users3,4,6,8; SNR-10,-5,0,5,10,15dB; references5,12,20dB; paths2,4,random3-7 per user.','128 fresh anchors per reference/path group. Same observations for both methods; noise coupled across SNR. Three existing fits separately scored.','The high-SNR recovery wrapper is not evaluated. Both methods keep their existing iteration budgets.','SNR=K/v; reference strength is relative to one user. IncreasingK reduces pilot support per user and reference/aggregate-signal ratio.','Primary scores are arithmetic means of setting-level dB NMSE. Pooled NMSE and per-fit/per-setting scores are also supplied.','Pointwise95% paired block-bootstrap intervals are descriptive. A positive learned_gain_db means learned has lower error.','', 'K,SNR,LearnedNMSE,SparseNMSE,LearnedGain,95%CI']
    for r in rows:lines.append(f"{r['K']},{r['snr_db']:g},{r['learned_nmse_db']:.3f},{r['sparse_nmse_db']:.3f},{r['learned_gain_db']:.3f},[{r['gain_ci_low']:.3f},{r['gain_ci_high']:.3f}]")
    (OUT/'README.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
