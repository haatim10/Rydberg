"""Write m2_timing/ADDENDUM.md from the follow-up result files (no hand-copied numbers).

  .venv/bin/python -m experiments.final_filter_single_c.m2_timing.addendum
  .venv/bin/python -m experiments.final_filter_single_c.report     # appends it to REPORT.md
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = 10.74
SCOPES = (('full_grid', 'Full grid'), ('snr_30_60', '30–60 dB (all RSR)'), ('rsr5_above_30', 'RSR 5 > 30 dB'),
          ('snr31p25_offgrid', '31.25 dB (off-grid, not in limit)'))


def f(x, d=2, sign=False):
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def timing_table(t, verdict):
    scopes = [(k, lab) for k, lab in SCOPES if k in t['summary']['A']]
    out = ['| Arm | ' + ' | '.join(f'{lab} p90 / max ms' for _, lab in scopes) +
           f" | p90 ratio vs A ({' / '.join(lab.split(' (')[0] for _, lab in scopes)}) |" +
           (' 10.74 ms: full grid and 30–60 | 10.74 ms: RSR 5 > 30 |' if verdict else ''),
           '| --- ' * (len(scopes) + 2 + (2 if verdict else 0)) + '|']
    for arm, v in t['summary'].items():
        ratio = '—' if arm == 'A' else ' / '.join(f"{t['p90_ratio_vs_A'][arm][k]:.3f}" for k, _ in scopes)
        row = f'| {arm} | ' + ' | '.join(f"{v[k]['p90_ms']:.2f} / {v[k]['max_ms']:.1f}" for k, _ in scopes) + f' | {ratio} |'
        if verdict:
            cap = v['absolute_cap']
            row += f" {'pass' if cap['full_grid_and_snr_30_60'] else '**fail**'} | {'pass' if cap['rsr5_above_30'] else '**fail**'} |"
        out.append(row)
    return '\n'.join(out)


def main():
    s = json.loads((HERE/'results/followup_c3_summary.json').read_text())
    cloud = json.loads((HERE/'results/timing_cloud_x86_diagnostic.json').read_text())
    m2_path = HERE/'results/timing_m2.json'
    m2 = json.loads(m2_path.read_text()) if m2_path.exists() else None
    ag = s['aggregates']
    labels = dict(grid='Full grid (153)', grid_30_60='30–60 dB (81)', offgrid_snr='Off-grid SNR, grid RSR (45)',
                  **{'snr31.25': '31.25 dB, all RSR (18)'}, rsr0='RSR 0 (66)', rsr8='RSR 8 (66)', rsr16='RSR 16 (66)')
    acc = ['| Scope | A | C2 | C3 | C2 − A [95% CI] | C3 − A [95% CI] | C3 − C2 [95% CI] |', '| --- ' * 7 + '|']
    for k, lab in labels.items():
        v = ag[k]
        d = lambda key: f"{f(v['diff'][key]['point'], sign=True)} [{f(v['diff'][key]['ci95'][0], sign=True)}, {f(v['diff'][key]['ci95'][1], sign=True)}]"
        acc.append(f"| {lab} | {f(v['mean_setting_nmse_db']['A'])} | {f(v['mean_setting_nmse_db']['C2'])} | "
                   f"{f(v['mean_setting_nmse_db']['C3'])} | {d('C2-A')} | {d('C3-A')} | {d('C3-C2')} |")
    at31 = [r for r in s['rows'] if r['snr'] == 31.25 and r['rsr'] in (12., 16., 20.)]
    t31 = ['| Cell | EM tail | C2 − A dB | C3 − A dB |', '| --- | --- | --- | --- |'] + [
        f"| `{r['cell']}` | {r['em_tail']} | {f(r['diff']['C2-A']['point'], sign=True)} | {f(r['diff']['C3-A']['point'], sign=True)} |"
        for r in at31]
    worse = s['Q2_cells_C3_worse_than_C2_by_over_0p3dB']
    worst = max(worse, key=lambda r: r['c3_minus_c2']) if worse else None
    lim = s['limits_descriptive']
    q1 = s['Q1_31p25']
    if m2 is None:
        m2_text = ('**Pending: not yet run on the Apple M2.** This session runs on a cloud x86 machine (Intel Xeon, 4 cores) '
                   'and could not reach the M2. Run on the M2, from the repository root with nothing else running:\n\n'
                   '```bash\n.venv/bin/python -m experiments.final_filter_single_c.m2_timing.timing_interleaved --tag m2\n```\n\n'
                   'Then regenerate this addendum and the report:\n\n'
                   '```bash\n.venv/bin/python -m experiments.final_filter_single_c.m2_timing.addendum\n```\n\n'
                   '```bash\n.venv/bin/python -m experiments.final_filter_single_c.report\n```\n\n'
                   'Until then, **no pass/fail against 10.74 ms exists for C2 or C3 on the reference hardware.**')
    else:
        m2_text = (f"Machine: {m2['environment']['cpu']} ({m2['environment']['platform']}). Load average before/after: "
                   f"{', '.join(f'{x:.2f}' for x in m2['load_average_before'])} / {', '.join(f'{x:.2f}' for x in m2['load_average_after'])}. "
                   f"{m2['calls_per_arm']} timed calls per arm.\n\n" + timing_table(m2, True))
    text = f"""
---

# ADDENDUM (post hoc, 31 October 2026): M2 timing and arm C3

**Everything in this addendum was planned after the main test results were seen.**
It does not change the frozen results, choices or verdicts above. Pre-registration
for the addendum: [m2_timing/configs/followup_preregistration.json](m2_timing/configs/followup_preregistration.json),
committed before any follow-up data. Code and results: [m2_timing/](m2_timing/).

## A1. Runtime limit and method

- **The limit is the original pre-registered one:** absolute p90 ≤ 10.74 ms, one CPU
  thread, double precision. The 1.02× arm-A ratio in Section 4 was only the
  fallback for the cloud machine, where arm A itself exceeded 10.74 ms.
- **Method:** arms A, C2 and C3 run interleaved in one process. Each world and fit
  calls all three back to back on the same inputs, with the order rotated per
  call. There is a warm-up and nothing else runs. Each arm makes 1,377 calls
  (459 grid worlds × 3 fits). Online outputs are checked to equal the offline
  arm computation exactly at the first world of every setting.
- **Scopes.** The follow-up request calls the second scope the "30–60 dB target
  range" (all RSR). The main pre-registration defined the target range as RSR 5
  above 30 dB. Both are reported. The pass/fail columns apply the limit to the
  full grid together with 30–60 dB, and separately to RSR 5 above 30 dB.

## A2. Apple M2 timing

{m2_text}

## A3. Cloud diagnostic (not an M2 result, no pass/fail)

The same interleaved script on the cloud machine ({cloud['environment']['cpu'].replace('model name	: ', '')}):

{timing_table(cloud, False)}

Interleaving removes most of the drift between the two separate timing windows in
Section 6. The paired per-call ratio against A has a median of
{cloud['paired_call_ratio_vs_A']['C2']['p50_ms']:.4f} for C2 and
{cloud['paired_call_ratio_vs_A']['C3']['p50_ms']:.4f} for C3. On this machine A's p90 is already close to
10.74 ms at 30–60 dB, so these absolute values say nothing about the M2.

## A4. Arm C3: filter only where the EM tail is nonzero

C3 is C2 (c = 4, β = 1, nominal SNR > 30 dB), filtering only where the routed
EM-tail length is > 0. That means reference key 5 from 40 dB, reference keys 12/20
from 32.5 dB, and never at 31.25 dB. It was evaluated on fresh draws (seed
2026103121): 396 cells × 128 channels × 3 fits, with the main study's metrics and
20,000-draw block bootstrap. Arm A again reproduced the frozen receiver exactly
in every cell.

Mean-setting NMSE (dB) and differences:

{chr(10).join(acc)}

**Q1. Does C3 remove the > 1 dB losses at 31.25 dB? Yes.**
- C3 is identical to the table at 31.25 dB (difference exactly 0).
- On these fresh draws, C2 was > 1 dB worse than A in {len(q1['c2_cells_over_1db'])} cells at 31.25 dB
  ({', '.join(f'`{c}`' for c in q1['c2_cells_over_1db'])}).
- C3 has none.

{chr(10).join(t31)}

**Q2. Does C3 keep C2's gains elsewhere? No.**
- C3 is worse than C2 by more than 0.3 dB in {len(worse)} cells.
- All of them are at reference key 5 (RSR 0, 5 and 8) between 31.25 and 38.75 dB.
  There the receiver's EM tail is zero, so C3 stops filtering where C2 gained most.
- The worst is `{worst['cell'] if worst else '—'}`, where C3 is {f(worst['c3_minus_c2'], sign=True) if worst else '—'} dB worse than C2.
- Elsewhere C3 ≈ C2. At RSR 16, C3 is slightly better because it skips 31.25 dB.

**Against the table (main-study limits, descriptive because post hoc):**
- C3: L1 {f(lim['L1_full'], sign=True)} dB full grid and {f(lim['L1_30_60'], sign=True)} dB at 30–60 dB.
  L2 worst grid setting {f(lim['L2_worst_db'], sign=True)} dB (`{lim['L2_worst']}`).
  L3: {len(lim['L3_cells'])} settings with BER harm.
- On the same fresh draws, C2's worst grid setting is {f(lim['L2_C2_worst_db'], sign=True)} dB, with
  {len(lim['L3_C2_cells'])} BER-harm settings.
- BER is identical across A, C2 and C3 in every scope, and zero at 30–60 dB.

![C2 and C3 minus A](m2_timing/figures/followup_c3_vs_c2.png)

**Reading.**
- The 31.25 dB losses do not come from the filter strength. They come from the
  frozen receiver's routing at that point: global start, zero-length tail, and a
  30 dB table key. Removing the filter wherever the tail is zero fixes 31.25 dB at
  RSR 12/16/20, but also removes the large RSR 5 gains between 32.5 and 38.75 dB.
- On these draws, C2 is ahead of C3 by {f(ag['grid']['diff']['C3-C2']['point'])} dB over the full grid and
  {f(ag['grid_30_60']['diff']['C3-C2']['point'])} dB at 30–60 dB.
- So whether C2 replaces the table still depends on the M2 timing (A2). C3 is the
  more conservative variant if you want no setting to lose to the table at all.
- A narrower variant that skips the filter only at the 31.25 dB mismatch, or a fix
  to that routing quirk, was not tested.
"""
    c4_path = HERE/'results/followup_c4_summary.json'
    if c4_path.exists():
        text += c4_section(json.loads(c4_path.read_text()))
    confirm = HERE/'results/confirm_c4_summary.json'
    if confirm.exists():
        text += confirm_section(json.loads(confirm.read_text()), m2)
    (HERE/'ADDENDUM.md').write_text(text.lstrip('\n'))


def confirm_section(s, m2):
    """A6: one confirmation run of the frozen C4 on new seeds against the main-study limits."""
    lim, ag = s['limits_descriptive'], s['aggregates']
    l1 = lim['L1_full'] <= .3 and lim['L1_30_60'] <= .3
    l2 = lim['L2_worst_db'] <= 1.
    l3 = not lim['L3_cells']
    ok = lambda b: 'pass' if b else '**fail**'
    if m2 is None:
        l4 = 'pending (M2 run, A2)'
    else:
        cap = m2['summary']['C4']['absolute_cap']
        l4 = ok(cap['full_grid_and_snr_30_60']) + ' (full grid and 30–60 dB); RSR 5 > 30 dB: ' + ok(cap['rsr5_above_30'])
    return f"""
## A6. Confirmation of C4 (frozen, new seeds)

C4 was frozen exactly as defined in A5 and tested once on new draws
(seed 2026110211, 396 cells × 128 channels × 3 fits). Nothing was selected on these
draws. Plan: [m2_timing/configs/confirm_c4.json](m2_timing/configs/confirm_c4.json).

| Limit (vs table) | Result | Verdict |
| --- | --- | --- |
| L1 full grid / 30–60 dB (≤ +0.3 dB) | {f(lim['L1_full'], sign=True)} / {f(lim['L1_30_60'], sign=True)} dB | {ok(l1)} |
| L2 worst grid setting (≤ +1.0 dB) | {f(lim['L2_worst_db'], sign=True)} dB (`{lim['L2_worst']}`) | {ok(l2)} |
| L3 grid settings with BER harm | {len(lim['L3_cells'])} | {ok(l3)} |
| L4 runtime (absolute 10.74 ms on the M2) | — | {l4} |
| Secondary: all 396 settings | worst {f(lim['all_cells_worst_db'], sign=True)} dB; {len(lim['all_cells_ber_harm'])} with BER harm | {ok(lim['all_cells_worst_db'] <= 1. and not lim['all_cells_ber_harm'])} |

- At 31.25 dB C4 beats the table by {f(-ag['snr31.25']['diff']['C4-A']['point'])} dB on average.
- Off-grid SNRs: {f(ag['offgrid_snr']['diff']['C4-A']['point'], sign=True)} dB. RSR 0: {f(ag['rsr0']['diff']['C4-A']['point'], sign=True)} dB.
  RSR 8: {f(ag['rsr8']['diff']['C4-A']['point'], sign=True)} dB. RSR 16: {f(ag['rsr16']['diff']['C4-A']['point'], sign=True)} dB.
- Outside the 31.25 dB band, C4 is identical to C2: {'yes' if s['Q2_identity']['identical_outside_band'] else '**no**'}.

**Status:** C4 {'meets every accuracy and BER limit' if (l1 and l2 and l3) else 'does **not** meet every accuracy/BER limit'} on confirmation data.
{'It replaces the table only once the M2 timing (A2) passes.' if m2 is None else ''}
"""


def c4_section(s):
    """A5: C4 = 31.25 dB routing fix + C2 filter (post hoc, fresh draws)."""
    import numpy as np
    ag = s['aggregates']
    labels = dict(grid='Full grid (153)', grid_30_60='30–60 dB (81)', offgrid_snr='Off-grid SNR, grid RSR (45)',
                  **{'snr31.25': '31.25 dB, all RSR (18)'}, rsr0='RSR 0 (66)', rsr8='RSR 8 (66)', rsr16='RSR 16 (66)')
    keys = ('C2-A', 'C3-A', 'C4-A', 'C4-C2', 'C4-C3')
    acc = ['| Scope | A | C4 | ' + ' | '.join(f'{k.replace("-", " − ")} [95% CI]' for k in keys) + ' |', '| --- ' * (3 + len(keys)) + '|']
    for k, lab in labels.items():
        v = ag[k]
        d = lambda key: f"{f(v['diff'][key]['point'], sign=True)} [{f(v['diff'][key]['ci95'][0], sign=True)}, {f(v['diff'][key]['ci95'][1], sign=True)}]"
        acc.append(f"| {lab} | {f(v['mean_setting_nmse_db']['A'])} | {f(v['mean_setting_nmse_db']['C4'])} | " + ' | '.join(d(x) for x in keys) + ' |')
    q1, q2, lim = s['Q1_31p25'], s['Q2_identity'], s['limits_descriptive']
    t31 = ['| Cell | EM tail frozen → C4 | C2 − A | C3 − A | C4 − A [95% CI] | C4 − C2 |', '| --- ' * 6 + '|']
    for c in q1['cells']:
        t31.append(f"| `{c['cell']}` | {c['frozen_tail']} → {c['c4_tail']} | {f(c['C2-A'], sign=True)} | {f(c['C3-A'], sign=True)} | "
                   f"{f(c['C4-A'], sign=True)} [{f(c['c4_minus_a_ci95'][0], sign=True)}, {f(c['c4_minus_a_ci95'][1], sign=True)}] | {f(c['C4-C2'], sign=True)} |")
    fixed = [c for c in q1['cells'] if c['c4_tail'] != c['frozen_tail']]
    lo, hi = min(-c['C4-A'] for c in fixed), max(-c['C4-A'] for c in fixed)
    t_path = HERE/'results/timing_cloud_x86_diagnostic_c4.json'
    timing = ''
    if t_path.exists():
        t = json.loads(t_path.read_text())
        r = t['raw_samples']
        q = lambda arm, cond: float(np.quantile([x['ms'] for x in r[arm] if cond(x)], .9))
        per = ' '.join(f"RSR {x:g}: C4 at 31.25 dB {q('C4', lambda z: z['snr'] == 31.25 and z['rsr'] == x):.2f} ms vs A at 32.5 dB "
                       f"{q('A', lambda z: z['snr'] == 32.5 and z['rsr'] == x):.2f} ms." for x in (12., 20.))
        timing = (f"""
**Timing (cloud diagnostic only; the M2 run in A2 is pending and now includes C4).**
Same interleaved method, four arms, with 31.25 dB worlds added as a separately
reported scope that is outside the 10.74 ms limit scopes.

{timing_table(t, False)}

- This cloud run was much slower overall than the earlier one in A3 (A's
  full-grid p90 is {t['summary']['A']['full_grid']['p90_ms']:.2f} ms against
  {json.loads((HERE/'results/timing_cloud_x86_diagnostic.json').read_text())['summary']['A']['full_grid']['p90_ms']:.2f} ms),
  so only within-run comparisons mean anything.
- On grid worlds C4 does exactly C2's work, and the paired per-call median ratio
  against A is {t['paired_call_ratio_vs_A']['C4']['p50_ms']:.4f}.
- At 31.25 dB, C4 adds 10 EM steps at RSR 12/20. That is the same work the frozen
  receiver already does at 32.5 dB, so it adds no new worst case. {per}
""")
    return f"""
## A5. Arm C4: the 31.25 dB routing fix (post hoc)

Pre-registration: [m2_timing/configs/followup_c4_preregistration.json](m2_timing/configs/followup_c4_preregistration.json),
committed before any C4 data.

**What C4 changes.** For nominal SNR in (30, 31.25] dB the frozen receiver uses
the global start, but its nearest table key (30 dB) holds an "adaptive" record.
The family mismatch makes it fall back to a zero-length EM tail. A 0.05 dB scan
over 20–60 dB confirmed this is the only place a mismatch occurs. C4 instead takes
the tail from the nearest higher key with a matching record (32.5 dB): 10 EM
steps at reference keys 12/20, and still 0 at key 5. It then applies C2's filter
(c = 4 above 30 dB). Unlike A–C3, C4 deliberately changes the receiver upstream of
the filter, but only inside that band.

Fresh draws: seed 2026110201, 396 cells × 128 channels × 3 fits. Same metrics and
20,000-draw block bootstrap as before. Arm A reproduced the frozen receiver
exactly in every cell.

{chr(10).join(acc)}

**Q1. 31.25 dB: {'pass' if q1['passed'] else '**fail**'}.**
- No 31.25 dB cell has C4 more than 1 dB worse than the table. On these draws C2
  had {len(q1['c2_cells_over_1db'])} such cells and C3 had {len(q1['c3_cells_over_1db'])}.
- Where the fix adds the tail (RSR 12/16/20), C4 beats the table by
  {lo:.1f}–{hi:.1f} dB, because the zero-tail fallback was costing that much.
- Where the fixed tail is still 0 (RSR 0/5/8), C4 equals C2.

{chr(10).join(t31)}

**Q2. Identity elsewhere: {'yes' if q2['identical_outside_band'] else '**no**'}.**
- Outside the {len(q2['mismatch_cells'])} mismatch cells, C4 equals C2 exactly (max abs
  difference {q2['max_abs_c4_minus_c2_outside_band']:g}), so it keeps all of C2's gains.
- Grid results are therefore identical to C2's, because 31.25 dB is not a grid point.

**Against the table (descriptive, post hoc).**
- L1 {f(lim['L1_full'], sign=True)} dB full grid and {f(lim['L1_30_60'], sign=True)} dB at 30–60 dB.
- Worst grid setting {f(lim['L2_worst_db'], sign=True)} dB (`{lim['L2_worst']}`); worst over all 396
  settings {f(lim['all_cells_worst_db'], sign=True)} dB.
- BER-harm settings: {len(lim['L3_cells'])} on the grid and {len(lim['all_cells_ber_harm'])} overall.
- BER is identical across arms in every scope.

![C2, C3 and C4 minus A](m2_timing/figures/followup_c4.png)
{timing}
**Reading.**
- C4 keeps everything C2 gains and replaces C2's only weak point, the losses at
  31.25 dB, with a large gain. It is the best of the variants tested.
- Its adoption still hinges on the M2 timing (A2). It also changes the frozen
  routing, a receiver change rather than a filter change, so it would need the
  same freeze-then-test treatment as the main study before going into the paper.
"""
    print('ADDENDUM.md written; M2 timing', 'present' if m2 else 'pending')


if __name__ == '__main__':
    main()
