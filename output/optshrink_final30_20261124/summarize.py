"""Check classical replay against the archive before reporting paired results."""
from pathlib import Path
import json
import numpy as np
from evaluate import OUT, REPO, OLD, FITS, CONTROLS, METHODS, archive, read_json

names = ('learned',) + CONTROLS
labels = ('Final learned receiver', 'Tuned OptShrink', 'Rank-searched OptShrink, final filter',
          'Rank-searched OptShrink, in-loop filter', 'EM-GS, 100 updates')
groups = {'learned':list(range(len(FITS))), **{m:[METHODS.index(m)] for m in CONTROLS}}
specs = archive.SPECS
error = np.zeros((2,len(specs),len(METHODS),16))
power = np.zeros((2,len(specs),16))
seen = set()
for b in range(2):
    for j,spec in enumerate(specs):
        cell = archive.load(OUT/'cells'/f"bank{b}_{spec['id']}.npz")
        np.testing.assert_array_equal(cell['methods'],METHODS)
        ids = cell['ids'].tolist()
        assert len(set(ids)) == 16 and not seen.intersection(ids)
        seen.update(ids)
        error[b,j] = cell['squared_error']
        power[b,j] = cell['power']
assert len(seen)==4096
db = 10*np.log10(error.sum(axis=(0,3))/power.sum(axis=(0,2))[:,None])
ratio = error/power[:,:,None,:]
reference = read_json(OLD/'summary.json')
classic_max_delta = 0.
for j,sp in enumerate(specs):
    for name in CONTROLS:
        original=reference['cells'][sp['id']][name]
        index=METHODS.index(name)
        classic_max_delta=max(classic_max_delta,abs(float(db[j,index])-original['nmse_db']))
        for threshold in (.5,1.,2.):
            rate=float((ratio[:,j,index]>threshold).mean())
            assert rate==original['exceedance'][str(threshold)],(sp['id'],name,threshold,rate,original)
assert classic_max_delta<1e-6,classic_max_delta
timings=[read_json(OUT/'timing'/f"{s['id']}.json")['ms'] for s in specs[:126]]
means={}
per_cell={}
for j,spec in enumerate(specs):
    per_cell[spec['id']]={n:dict(nmse_db=float(db[j,ix].mean()),
        above_one=float((ratio[:,j,ix,:]>1).mean())) for n,ix in groups.items()}
for name,indices in groups.items():
    times=[v for samples in timings for i in indices for v in samples[METHODS[i]]]
    assert len(times)==378*len(indices) and np.isfinite(times).all()
    headline=float(db[:126,indices].mean())
    # Separate direct recomputation, iterating channel errors and powers by cell.
    manual=np.mean([10*np.log10(sum(error[b,j,i,k] for b in range(2) for k in range(16)) /
                                sum(power[b,j,k] for b in range(2) for k in range(16)))
                    for j in range(126) for i in indices])
    np.testing.assert_allclose(headline,manual,rtol=1e-12)
    means[name]=dict(nmse_db=headline, mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),
                     calls=len(times),rates={str(t):float((ratio[:,:126,indices,:]>t).mean())
                     for t in (.5,1.,2.)})
    if name in CONTROLS: np.testing.assert_allclose(headline,reference['primary'][name],atol=1e-6,rtol=0)
stress = {s['id']:per_cell[s['id']] for s in specs[126:]}
for p,h in read_json(OUT/'protocol.json')['archive_manifests'].items():assert archive.sha(REPO/p)==h
# Reuse the archive's paired bootstrap design. Four pre-specified contrasts;
# resample within bank and condition, keeping all estimators and fits paired.
rng=np.random.default_rng(archive.CONFIG['bootstrap_seed'])
boot=[]
for i in range(0,4000,50):
    w=rng.multinomial(16,np.ones(16)/16,size=(50,2,126))
    e=np.einsum('rbcn,bcmn->rcm',w,error[:,:126],optimize=True)
    p=np.einsum('rbcn,bcn->rc',w,power[:,:126],optimize=True)
    d=10*np.log10(e/p[...,None])
    learned=d[:,:,:3].mean(axis=2)
    boot.append((d[:,:,3:]-learned[:,:,None]).mean(axis=1))
deltas=np.concatenate(boot)
contrasts={}
q=.05/(2*len(CONTROLS))
for i,c in enumerate(CONTROLS):
    a=means[c]; l=means['learned']
    contrasts[c]=dict(gain_db=a['nmse_db']-l['nmse_db'],
        adjusted_95_ci_db=np.quantile(deltas[:,i],[q,1-q]).tolist(),
        learned_fraction_of_runtime=l['mean_ms']/a['mean_ms'])
summary=dict(primary=means,contrasts=contrasts,stress=stress,per_condition=per_cell,
    fit_scores_db=dict(zip(FITS,db[:126,:3].mean(0).tolist())),primary_channels=4032,stress_channels=64,
    data_checks=dict(unique_channels=len(seen),verified_input_file_hashes=512,
        original_classical_max_abs_cell_delta_db=float(classic_max_delta),
        original_classical_threshold_rates_match_all_cells=True,
        scalar_recalculation_of_headline='passed',original_source_manifests_intact=True))
archive.write(OUT/'summary.json',summary)
lines=['Final 30-pilot learned receiver and archived OptShrink baselines','',
    'N=32, K=3, P=30. All three frozen context30 checkpoints (9101, 9102, 9103); no training or retuning.',
    'All 4,096 worlds regenerated and checked against archived observations and truth. The primary comparison uses 4,032 worlds (126 conditions x 32). The 64 stress worlds are reported separately.',
    'Each cell pools squared error and channel energy before converting to dB. Equal-weight mean over the 126 cell scores, then over separately scored learned fits. No ensemble.',
    'Failure is strictly per-channel squared error / channel energy > 1, on the linear scale; fit-specific rates averaged.',
    'Mean complete-call times on one CPU thread, double precision, batch size one. 126 separate timing worlds, 3 interleaved repetitions per method/fit after warmup. Settings and initialisation/refit included; loading and training excluded.','',
    'Method | Mean condition NMSE (dB) | Mean time (ms) | P(NMSE > 1), %']
for name,label in zip(names,labels):
    m=means[name]
    lines.append(f"{label} | {m['nmse_db']:.4f} | {m['mean_ms']:.4f} | {100*m['rates']['1.0']:.3f}")
lines.extend(['','Positive gain means lower error for the learned receiver. Family-wise 95% paired bootstrap intervals across the four contrasts, conditional on fitted models and test settings.'])
for name,c in contrasts.items():
    lo,hi=c['adjusted_95_ci_db']
    lines.append(f"{name}: gain {c['gain_db']:.4f} dB [{lo:.4f}, {hi:.4f}], learned time / comparator time {c['learned_fraction_of_runtime']:.4f}")
lines.extend(['','Stress cases (NMSE in dB, excluded from primary averages)'])
for case,scores in stress.items():
    lines.append(case+': '+', '.join(f"{m} {scores[m]['nmse_db']:.3f}" for m in names))
lines.extend(['',f'Largest absolute per-cell discrepancy vs archived classical NMSE: {classic_max_delta:.3g} dB. All archived classical threshold rates reproduced.',
    'The final, frozen fits are evaluated on a previously inspected test bank. Runtimes are specific to this replay; use the mean-to-mean comparison here and do not combine it with the separate Sparse+EM p90 study.',
    'Details: protocol.json (inputs and scope), summary.json (metrics and audit), cells/ and timing/ (per-world errors and call timings), evaluate.py and summarize.py (reproduction).'])
(OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
