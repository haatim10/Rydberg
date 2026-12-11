"""Reporting-only redraw of the saved longer-search diagnostic.

No observations, fits, selection decisions, budgets or statistics are changed.
The legend is outside the data axes so it cannot conceal confidence intervals.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/gdap-long-search-mpl')
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'results/gdap_long_search_20261102'
METHODS=('gdap','fast_gdap','hs1','hs4')
LABELS={'gdap':'Affine GDAP','fast_gdap':'Affine Fast GDAP',
        'hs1':'Rician HS-GS (1 sweep)','hs4':'Rician HS-GS (4 sweeps)'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def redraw(out):
    out=Path(out)
    source=out/'long_search_summary.json'
    before=sha(source)
    summary=json.loads(source.read_text())
    assert summary['status']=='complete' and len(summary['cells'])==6
    assert summary['independent_anchors']==96 and summary['condition_cases']==192
    budgets=summary['budget_order']
    assert budgets==['25/100','25/200','100/200']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'axes.labelsize':11.5,'axes.titlesize':12,
                         'legend.fontsize':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.6))
    x=np.arange(len(METHODS));colors=('#777777','#D55E00','#0072B2')
    for j,budget in enumerate(budgets):
        points=np.array([summary['methods'][m]['budgets'][budget]['mean_setting_nmse_db'] for m in METHODS])
        ci=np.array([summary['methods'][m]['budgets'][budget]['ci95_db'] for m in METHODS])
        positions=x+(j-1)*.18
        axes[0].vlines(positions,ci[:,0],ci[:,1],color=colors[j],lw=1.4)
        axes[0].plot(positions,points,'o',color=colors[j],ms=5.7,label=budget)
    axes[0].set_xticks(x,[LABELS[m] for m in METHODS],rotation=17,ha='right')
    axes[0].set_ylabel('Mean condition-level NMSE (dB)')
    axes[0].set_title('Candidate / final-update budgets',pad=12)
    axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1.21),
                   ncol=3,frameon=False,columnspacing=1.7,handletextpad=.5)
    gain=np.array([summary['methods'][m]['longer_search_gain_db'] for m in METHODS])
    ci=np.array([summary['methods'][m]['longer_search_ci95_db'] for m in METHODS])
    axes[1].hlines(x,ci[:,0],ci[:,1],color='#0072B2',lw=1.7)
    axes[1].plot(gain,x,'o',color='#0072B2',ms=6)
    axes[1].set_yticks(x,[LABELS[m] for m in METHODS]);axes[1].invert_yaxis()
    axes[1].axvline(0,color='#888888',lw=1)
    axes[1].set_xlabel('Gain from longer rank search (dB)')
    axes[1].set_title('25 to 100 candidate updates\nFinal fit fixed at 200 updates',pad=12)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Longer rank-search diagnostic — paired 95% intervals',y=.975,fontsize=15)
    fig.text(.5,.055,'RSR 12 dB; SNR 0 and 20 dB; paths 2, 4, random 3–7; 32 shared anchors per regime.',ha='center',fontsize=10)
    fig.text(.5,.015,'Positive gain favours the longer search. Secondary six-cell diagnostic; no main-method retuning.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.07,right=.99,bottom=.26,top=.72,wspace=.50)
    folder=out/'figures';folder.mkdir(exist_ok=True)
    generated={}
    for ext in ('png','pdf','svg'):
        target=folder/f'gdap_long_search.{ext}'
        fig.savefig(target,dpi=220,bbox_inches='tight')
        generated[str(target.relative_to(out))]=sha(target)
    plt.close(fig)
    assert sha(source)==before
    ledger=dict(summary_sha256=before,generator_sha256=sha(__file__),
                generated_hashes=generated,statistics_unchanged=True,
                change='Move legend outside data axes and clarify budget labels; no numerical changes.')
    (out/'long_search_figure_validation.json').write_text(json.dumps(ledger,indent=2)+'\n')
    return ledger


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT)
    args=parser.parse_args();print(json.dumps(redraw(args.out),indent=2))
