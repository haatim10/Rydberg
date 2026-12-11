"""Paired statistics and figures for the explicitly adapted GDAP comparison."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/gdap-comparison-mpl')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/gdap_comparison_20261102'
GROUPS = {'receiver_mean': ['receiver_9101', 'receiver_9102', 'receiver_9103'],
          'adaptive_mean': ['adaptive_9101', 'adaptive_9102', 'adaptive_9103']}
LABELS = {'gdap': 'Affine GDAP', 'fast_gdap': 'Affine Fast GDAP',
          'hs1': 'Rician HS-GS (1 sweep)', 'hs4': 'Rician HS-GS (4 sweeps)',
          'em100': 'Rician EM (100)', 'adaptive_mean': 'Learned controller alone',
          'receiver_mean': 'Complete proposed receiver', 'compact_sparse': 'Sparse + EM',
          'perfect_csi': 'Known channel'}
COLORS = {'gdap': '#D55E00', 'fast_gdap': '#E69F00', 'hs1': '#882255',
          'hs4': '#CC79A7', 'em100': '#777777', 'adaptive_mean': '#009E73',
          'receiver_mean': '#0072B2', 'compact_sparse': '#222222', 'perfect_csi': '#BBBBBB'}
STYLES = {'gdap': '-', 'fast_gdap': '--', 'hs1': '-.', 'hs4': ':', 'em100': ':',
          'adaptive_mean': '--', 'receiver_mean': '-', 'compact_sparse': '-.', 'perfect_csi': ':'}
MAIN = ['gdap', 'fast_gdap', 'hs1', 'em100', 'adaptive_mean', 'receiver_mean', 'compact_sparse']
REGIONS = ['all', 'ordinary', 'weak_target', 'high']

def read_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def metadata(stem):
    match = re.fullmatch(r'(L2|L4|random3to7)_rsr([\d.]+)_snr([\d.]+)', stem)
    if not match:
        raise ValueError(f'Unexpected cell name: {stem}')
    regime, ref, snr = match.groups()
    return regime, float(ref), float(snr)

def expanded(a, names):
    result = list(names)
    values = [a]
    for name, members in GROUPS.items():
        if all(m in names for m in members):
            result.append(name)
            values.append(a[[names.index(m) for m in members]].mean(0, keepdims=True))
    return np.concatenate(values), result

def belongs(region, ref, snr):
    return {'all': True, 'ordinary': snr <= 20, 'weak_target': ref == 5 and snr > 30,
            'high': snr >= 40}[region]

def score(out, bootstrap=20000, partial=False):
    protocol_digest = sha(out/'protocol.json')
    paths = sorted((out / 'controls/gdap').glob('*.npz'))
    control_methods = ('gdap','fast_gdap','hs1','hs4')
    if partial:
        control_methods = tuple(m for m in control_methods
                                if all((out/'controls'/m/p.name).exists() for p in paths))
    if not partial and len(paths) != 153:
        raise ValueError(f'Need all153 cells, found {len(paths)}')
    data, source_hashes = [], {}
    canonical_names = None
    for path in paths:
        replay_path = out / 'replay' / path.name
        control_paths = [out/'controls'/m/path.name for m in control_methods]
        if partial and (not replay_path.exists() or not all(p.exists() for p in control_paths)):
            continue
        controls, replay = [read_npz(p) for p in control_paths], read_npz(replay_path)
        observation_path = out/'observations'/path.name
        observation_digest = sha(observation_path)
        obs = read_npz(observation_path)
        assert str(obs['protocol_sha256']) == protocol_digest
        for item in [*controls,replay]:
            assert str(item['protocol_sha256']) == protocol_digest
            assert str(item['observation_sha256']) == observation_digest
            for key in ('indices','local_indices','truth_energy'):
                np.testing.assert_array_equal(item[key],obs[key])
        control = dict(controls[0])
        control['errors'] = np.concatenate([c['errors'] for c in controls])
        control['method_names'] = np.concatenate([c['method_names'] for c in controls])
        for c in controls:
            np.testing.assert_array_equal(c['truth_energy'], replay['truth_energy'])
        np.testing.assert_array_equal(control['truth_energy'], replay['truth_energy'])
        names = list(map(str, replay['method_names'])) + list(map(str, control['method_names']))
        if canonical_names is None:
            canonical_names = names
        assert names == canonical_names
        err = np.concatenate((replay['errors'], control['errors']))
        assert np.isfinite(err).all() and np.all(err >= 0)
        energy = np.asarray(control['truth_energy'])
        assert np.all(energy > 0)
        regime, ref, snr = metadata(path.stem)
        item = dict(cell=path.stem, regime=regime, rsr=ref, snr=snr, errors=err,
                    energy=energy, count=len(energy), names=names)
        bp = out / 'ber' / path.name
        if not bp.exists():
            bp = out / 'ber/cells' / path.name
        if bp.exists():
            b = read_npz(bp)
            assert str(b['protocol_sha256']) == protocol_digest
            assert str(b['observation_sha256']) == observation_digest
            for key in ('indices','local_indices'):
                np.testing.assert_array_equal(b[key],obs[key])
            bn = list(map(str, b['method_names']))
            counts = b['errors_per_user'].sum(-1)
            item['bit_errors'] = np.stack([counts[bn.index(n)] for n in names])
            item['perfect_errors'] = counts[bn.index('perfect_csi')]
            source_hashes[str(bp.relative_to(out))] = sha(bp)
        elif not partial:
            raise ValueError(f'Missing BER: {path.name}')
        data.append(item)
        for p in (*control_paths, replay_path):
            source_hashes[str(p.relative_to(out))] = sha(p)
    assert data
    if partial and not all('bit_errors' in d for d in data):
        for d in data:
            d.pop('bit_errors',None)
            d.pop('perfect_errors',None)
    full_names = expanded(np.zeros((len(canonical_names), 1)), canonical_names)[1]
    size = len(full_names)
    region_boot = {r: np.zeros((size, bootstrap)) for r in REGIONS}
    region_ber_boot = {r: np.zeros((size, bootstrap)) for r in REGIONS}
    region_count = dict.fromkeys(REGIONS, 0)
    rng = np.random.default_rng(2026110208)
    rows = []
    for regime in ['L2', 'L4', 'random3to7']:
        for ref in [5., 12., 20.]:
            block = [d for d in data if d['regime'] == regime and d['rsr'] == ref]
            if not block:
                continue
            count = block[0]['count']
            w = rng.multinomial(count, np.full(count, 1/count), size=bootstrap).T.astype(float)
            for d in block:
                assert d['count'] == count
                e, energy = d['errors'], d['energy']
                point, _ = expanded(10*np.log10(np.maximum(e.sum(1), 1e-300)/energy.sum()), canonical_names)
                boot, _ = expanded(10*np.log10(np.maximum(e @ w, 1e-300)/(energy @ w)[None]), canonical_names)
                severe, _ = expanded((e/energy[None] > 1).mean(1), canonical_names)
                values = {n: {'nmse_db': float(point[i]), 'ci95_db': np.quantile(boot[i], [.025,.975]).tolist(),
                              'severe_rate': float(severe[i])} for i,n in enumerate(full_names)}
                bboot = None
                if 'bit_errors' in d:
                    bp, _ = expanded(d['bit_errors'].mean(1)/384, canonical_names)
                    bboot, _ = expanded((d['bit_errors'] @ w)/(384*count), canonical_names)
                    for i,n in enumerate(full_names):
                        values[n].update(ber=float(bp[i]), ber_ci95=np.quantile(bboot[i], [.025,.975]).tolist())
                    values['perfect_csi'] = {'ber': float(d['perfect_errors'].mean()/384)}
                row = {k:d[k] for k in ('cell','regime','rsr','snr','count')}
                row['methods'] = values
                rows.append(row)
                for region in REGIONS:
                    if belongs(region, ref, d['snr']):
                        region_count[region] += 1
                        region_boot[region] += boot
                        if bboot is not None:
                            region_ber_boot[region] += bboot
    regions = {}
    for region in REGIONS:
        selected = [d for d in data if belongs(region, d['rsr'], d['snr'])]
        selected_rows = [r for r in rows if belongs(region, r['rsr'], r['snr'])]
        count = region_count[region]
        if not count:
            continue
        nb, bb = region_boot[region]/count, region_ber_boot[region]/count
        pooled, _ = expanded(np.sum([d['errors'].sum(1) for d in selected],0)/
                             sum(d['energy'].sum() for d in selected), canonical_names)
        values, contrasts = {}, {}
        gi = full_names.index('gdap')
        for i,n in enumerate(full_names):
            v = dict(mean_setting_nmse_db=float(np.mean([r['methods'][n]['nmse_db'] for r in selected_rows])),
                     ci95_db=np.quantile(nb[i],[.025,.975]).tolist(), pooled_linear_nmse=float(pooled[i]),
                     severe_rate=float(np.mean([r['methods'][n]['severe_rate'] for r in selected_rows])))
            gain = nb[gi]-nb[i]
            c = dict(gain_over_gdap_db=float(np.mean([r['methods']['gdap']['nmse_db']-r['methods'][n]['nmse_db'] for r in selected_rows])),
                     ci95_db=np.quantile(gain,[.025,.975]).tolist())
            if 'ber' in selected_rows[0]['methods'][n]:
                v['ber'] = float(np.mean([r['methods'][n]['ber'] for r in selected_rows]))
                v['ber_ci95'] = np.quantile(bb[i],[.025,.975]).tolist()
                c['ber_reduction_percentage_points'] = float(100*np.mean([r['methods']['gdap']['ber']-r['methods'][n]['ber'] for r in selected_rows]))
                c['ber_reduction_ci95_pp'] = np.quantile(100*(bb[gi]-bb[i]),[.025,.975]).tolist()
            if region == 'all' and n in ('hs1','receiver_mean'):
                c['familywise98_75_nmse_ci'] = np.quantile(gain,[.00625,.99375]).tolist()
                if 'ber' in v:
                    c['familywise98_75_ber_ci_pp'] = np.quantile(100*(bb[gi]-bb[i]),[.00625,.99375]).tolist()
            values[n], contrasts[n] = v,c
        regions[region] = dict(cells=count, methods=values, contrasts=contrasts)
    summary = dict(status='partial' if partial else 'complete', cells=rows, methods=full_names,
                   regions=regions, independent_anchors=sum(d['count'] for d in data if d['snr']==min(x['snr'] for x in data)),
                   condition_cases=sum(d['count'] for d in data), bootstrap=bootstrap,
                   statistics='Paired resampling within each reference/path block; same weights across SNR,methods,and trained fits. Mean-setting NMSE averages dB ratios of summed errors to summed energies. Neural fits average metrics, never channel estimates.',
                   inference='Conditional on these frozen models and this simulation grid; old test bank replay is not an independent new confirmation.',
                   source_hashes=source_hashes,protocol_sha256=protocol_digest)
    dump(out/'comparison_summary.json',summary)
    with (out/'comparison_table.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['region','method','mean_setting_nmse_db','pooled_linear_nmse','ber','severe_rate','gain_over_gdap_db'])
        writer.writeheader()
        for region, block in regions.items():
            for name in full_names:
                v=block['methods'][name]
                writer.writerow(dict(region=region,method=name,**{k:v.get(k) for k in ('mean_setting_nmse_db','pooled_linear_nmse','ber','severe_rate')},gain_over_gdap_db=block['contrasts'][name]['gain_over_gdap_db']))
    return summary

def savefig(fig, target):
    for ext in ('png','pdf','svg'):
        fig.savefig(target.with_suffix('.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)

def curves(summary, target, metric='nmse_db', methods=MAIN, maximum=60, title=''):
    fig, axes=plt.subplots(1,3,figsize=(14,4.7),sharey=True)
    for ax, ref in zip(axes,[5.,12.,20.]):
        rows=[r for r in summary['cells'] if r['rsr']==ref and r['snr']<=maximum]
        snrs=sorted(set(r['snr'] for r in rows))
        for name in methods:
            if not rows or name not in rows[0]['methods'] or metric not in rows[0]['methods'][name]:
                continue
            y=np.array([np.mean([r['methods'][name][metric] for r in rows if r['snr']==s]) for s in snrs])
            if metric=='ber':
                y=np.where(y>0,y,np.nan)
            ax.plot(snrs,y,label=LABELS.get(name,name),color=COLORS.get(name),ls=STYLES.get(name,'-'),
                    marker='o' if name=='gdap' else None,ms=3,lw=1.7)
        if metric=='ber':
            ax.set_yscale('log')
        ax.set_title(f'Reference strength {ref:g} dB')
        ax.set_xlabel('SNR (dB)');ax.set_xlim(0,maximum);ax.grid(alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean condition-level NMSE (dB)' if metric=='nmse_db' else 'Bit error rate')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.955))
    if summary['status']=='partial':
        title='Interim: '+title
    fig.suptitle(title,y=1.035,fontsize=15)
    footer='N=32, K=3, P=30; paired channels/pilots/noise; path regimes 2, 4, random 3–7. '
    footer+='Zero observed BER omitted on log axis.' if metric=='ber' else 'GDAP/Fast GDAP are affine, per-user adaptations of ISIT 2025.'
    fig.text(.5,.012,footer,ha='center',fontsize=10)
    fig.subplots_adjust(left=.065,right=.995,bottom=.18,top=.74,wspace=.12)
    savefig(fig,target)

def plots(summary,out):
    target=out/'figures';target.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.labelsize':12,'axes.titlesize':12,
                         'legend.fontsize':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    curves(summary,target/'gdap_receiver_nmse',title='Matched receiver comparison — 100-update classical fits')
    curves(summary,target/'gdap_receiver_nmse_ordinary',maximum=20,
           title='Ordinary SNR — same paired comparison, expanded view')
    curves(summary,target/'gdap_classical_nmse',methods=['gdap','fast_gdap','hs1','hs4','em100'],
           title='Matched rank-selected classical controls, with unstructured EM as reference')
    if all('ber' in r['methods']['gdap'] for r in summary['cells']):
        curves(summary,target/'gdap_receiver_ber',metric='ber',methods=MAIN+['perfect_csi'],maximum=30,title='Detection with the same Rician receiver and data observations')
        curves(summary,target/'gdap_receiver_ber_full',metric='ber',methods=MAIN+['perfect_csi'],title='Full-range detection comparison')
    fig, axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax, region in zip(axes,['all','ordinary']):
        block=summary['regions'][region]
        selected=[n for n in ['fast_gdap','hs1','hs4','em100','adaptive_mean','receiver_mean','compact_sparse'] if n in block['methods']]
        points=np.array([block['contrasts'][n]['gain_over_gdap_db'] for n in selected])
        ci=np.array([block['contrasts'][n]['ci95_db'] for n in selected])
        positions=np.arange(len(selected))
        ax.hlines(positions,ci[:,0],ci[:,1],color='#333333',lw=1.4)
        ax.plot(points,positions,'o',color='#333333')
        ax.set_yticks(range(len(selected)),[LABELS[n] for n in selected]);ax.invert_yaxis()
        ax.axvline(0,color='#888888',lw=1);ax.set_xlabel('NMSE gain over affine GDAP (dB)')
        ax.set_title('All 153 settings' if region=='all' else 'Ordinary SNR: 0–20 dB');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Paired NMSE gains: descriptive 95% intervals; positive favours the named method',fontsize=13)
    fig.tight_layout();savefig(fig,target/'gdap_paired_gains')
    # Longer-refit diagnostic retains the original25-step rank selection.
    longs=[n for n in summary['methods'] if n.endswith('_200')]
    if longs:
        fig,ax=plt.subplots(figsize=(9,4.7))
        bases=[n for n in ['gdap','fast_gdap','hs1','hs4'] if n+'_200' in longs]
        x=np.arange(len(bases));allv=summary['regions']['all']['methods']
        for j,steps in enumerate([100,200]):
            vals=[allv[n if steps==100 else n+'_200']['mean_setting_nmse_db'] for n in bases]
            ax.bar(x+(j-.5)*.32,vals,width=.32,label=f'{steps} final updates')
        ax.set_xticks(x,[LABELS[n] for n in bases]);ax.set_ylabel('Mean condition-level NMSE (dB)')
        ax.set_title('Longer refit sensitivity — rank selected with 25 candidate updates')
        ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();savefig(fig,target/'gdap_iteration_sensitivity')
    return target

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('--bootstrap',type=int,default=20000);parser.add_argument('--partial',action='store_true')
    parser.add_argument('--plots-only',action='store_true');parser.add_argument('--export',type=Path)
    a=parser.parse_args()
    summary=json.loads((a.out/'comparison_summary.json').read_text()) if a.plots_only else score(a.out,a.bootstrap,a.partial)
    target=plots(summary,a.out)
    if a.export:
        a.export.mkdir(parents=True,exist_ok=True)
        for p in target.iterdir():
            shutil.copy2(p,a.export/p.name)
        for name in ('comparison_summary.json','comparison_table.csv'):
            shutil.copy2(a.out/name,a.export/name)
    print(json.dumps({'status':summary['status'],'cells':len(summary['cells']),'figures':str(target)}))

if __name__=='__main__':main()
