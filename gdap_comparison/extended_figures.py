"""Reporting-only expanded-SNR figures; scientific inputs remain immutable."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/private/tmp/gdap-comparison-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .protocol import DEFAULT_OUT,ROOT,write_json
from .report import LABELS,COLORS,STYLES,MAIN

DEFAULT_NEGATIVE=ROOT/'results/gdap_negative_snr_20261102'
ZERO_FLOOR=1e-6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_sources(out,parent):
    original=json.loads((parent/'comparison_summary.json').read_text())
    negative=json.loads((out/'negative_snr_summary.json').read_text())
    assert original['status']==negative['status']=='complete'
    assert len(original['cells'])==153 and len(negative['cells'])==18
    assert original['protocol_sha256']==negative['parent_protocol_sha256']==sha(parent/'protocol.json')
    assert negative['protocol_sha256']==sha(out/'protocol.json')
    rows=original['cells']+negative['cells']
    assert len({r['cell'] for r in rows})==171
    return rows,dict(parent_summary_sha256=sha(parent/'comparison_summary.json'),
        negative_summary_sha256=sha(out/'negative_snr_summary.json'),
        parent_protocol_sha256=sha(parent/'protocol.json'),negative_protocol_sha256=sha(out/'protocol.json'))


def build_figure(rows,metric,maximum):
    """Return actual artists and exact values, permitting independent inspection."""
    methods=MAIN+(['perfect_csi'] if metric=='ber' else [])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':11,
        'axes.titlesize':12,'legend.fontsize':10,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(14.2,5.8),sharex=True,sharey=True)
    ledger=[]
    for ax,ref in zip(axes,(5.,12.,20.)):
        selected=[r for r in rows if r['rsr']==ref and r['snr']<=maximum]
        snrs=sorted({r['snr'] for r in selected})
        for method in methods:
            values=[]
            for snr in snrs:
                cell_values=[r['methods'][method][metric] for r in selected if r['snr']==snr]
                assert len(cell_values)==3
                values.append(float(np.mean(cell_values)))
            values=np.asarray(values)
            assert np.isfinite(values).all()
            plotted=np.where(values>0,values,np.nan) if metric=='ber' else values
            line,=ax.plot(snrs,plotted,label=LABELS[method],color=COLORS[method],ls=STYLES[method],
                marker='o' if method=='receiver_mean' else ('s' if method=='perfect_csi' else None),
                markerfacecolor='none',ms=3.8,lw=1.65,zorder=4 if method=='receiver_mean' else 3)
            line.set_gid(f'curve:{method}')
            zero_snrs=[]
            if metric=='ber':
                zero_snrs=np.asarray(snrs)[values==0].tolist()
                if zero_snrs:
                    markers=ax.scatter(zero_snrs,np.full(len(zero_snrs),ZERO_FLOOR),marker='v',
                        s=34,facecolors='none',edgecolors=COLORS[method],linewidths=1.15,zorder=5)
                    markers.set_gid(f'zeros:{method}')
            ledger.append(dict(metric=metric,range='full' if maximum==60 else 'ordinary',rsr=ref,
                method=method,snrs=snrs,values=values.tolist(),zero_snrs=zero_snrs,
                zero_display_floor=ZERO_FLOOR if metric=='ber' else None))
        ax.axvspan(-10,0,color='#d8d8d8',alpha=.32,zorder=0)
        boundary=ax.axvline(0,color='#999999',lw=.75,ls=':',zorder=1);boundary.set_gid('negative-boundary')
        ax.set_title(f'Reference strength: {ref:g} dB',pad=10)
        ax.set_xlabel('SNR (dB)',labelpad=6);ax.grid(True,color='#dedede',lw=.55)
        ax.set_xlim(-10,maximum)
        ax.set_xticks([-10,-5,0,5,10,15,20] if maximum==20 else [-10,0,10,20,30,40,50,60])
        if metric=='ber':
            ax.set_yscale('log')
            ax.set_ylim(ZERO_FLOOR*.55,1.)
    axes[0].set_ylabel('Mean condition-level NMSE (dB)' if metric=='nmse_db' else 'Bit error rate',labelpad=8)
    title='Channel estimation' if metric=='nmse_db' else 'Detection with a common Rician receiver'
    fig.suptitle(f'{title}: −10 to {maximum:g} dB',fontsize=16,fontweight='bold',y=.99)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.925),
               columnspacing=1.4,handlelength=2.7,handletextpad=.55)
    note='Gray band: separately documented −10/−5 dB extension; original 0–60 dB primary comparison unchanged.'
    second=('Downward triangles at 10⁻⁶ mark zero observed errors; this is a display level, not a BER estimate or bound.'
            if metric=='ber' else 'Same channels, pilots, known reference and noisy observations; fixed settings and checkpoints, no retraining.')
    setting='N=32, K=3, P=30; 128 paired anchors per reference/path group; curves average paths 2, 4, random 3–7.'
    coincident=maximum==20 and all(r['methods']['adaptive_mean'][metric]==r['methods']['receiver_mean'][metric]
                                 for r in rows if r['snr']<=maximum)
    if coincident:
        setting+=' Learned core and receiver overlap.'
    fig.text(.5,.022,setting+'\n'+note+'\n'+second,ha='center',fontsize=9.2,linespacing=1.3)
    fig.subplots_adjust(left=.067,right=.992,bottom=.20,top=.73,wspace=.15)
    return fig,ledger


def render(out,parent):
    rows,sources=read_sources(out,parent)
    target=out/'figures';target.mkdir(parents=True,exist_ok=True)
    ledger=[];generated={}
    for metric in ('nmse_db','ber'):
        for maximum,suffix in ((60,'full'),(20,'ordinary')):
            fig,values=build_figure(rows,metric,maximum);ledger.extend(values)
            basename=f'gdap_receiver_{"nmse" if metric=="nmse_db" else "ber"}_extended_{suffix}'
            for ext in ('png','pdf','svg'):
                path=target/f'{basename}.{ext}';fig.savefig(path,dpi=240)
                generated[path.name]=sha(path)
            plt.close(fig)
    write_json(target/'extended_plot_values.json',dict(**sources,report_source_sha256=sha(__file__),
        parent_report_source_sha256=sha(ROOT/'gdap_comparison/report.py'),
        values=ledger,generated_hashes=generated,zero_display_floor=ZERO_FLOOR,
        zero_ber='True zero values retained exactly; lines have gaps at zeros and downward triangles at1e-6 explicitly denote zero observed errors, not estimates or bounds.',
        no_new_pooled_primary_statistics=True))
    return generated


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT_NEGATIVE)
    parser.add_argument('--parent',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    generated=render(args.out,args.parent)
    print(json.dumps(dict(status='complete',figures=len(generated),directory=str(args.out/'figures'))))


if __name__=='__main__':main()
