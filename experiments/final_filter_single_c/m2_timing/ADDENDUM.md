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

**Pending: not yet run on the Apple M2.** This session runs on a cloud x86 machine (Intel Xeon, 4 cores) and could not reach the M2. Run on the M2, from the repository root with nothing else running:

```bash
.venv/bin/python -m experiments.final_filter_single_c.m2_timing.timing_interleaved --tag m2
```

Then regenerate this addendum and the report:

```bash
.venv/bin/python -m experiments.final_filter_single_c.m2_timing.addendum
```

```bash
.venv/bin/python -m experiments.final_filter_single_c.report
```

Until then, **no pass/fail against 10.74 ms exists for C2 or C3 on the reference hardware.**

## A3. Cloud diagnostic (not an M2 result, no pass/fail)

The same interleaved script on the cloud machine (Intel(R) Xeon(R) Processor @ 2.10GHz):

| Arm | Full grid p90 / max ms | 30–60 dB (all RSR) p90 / max ms | RSR 5 > 30 dB p90 / max ms | p90 ratio vs A (Full grid / 30–60 dB / RSR 5 > 30 dB) |
| --- | --- | --- | --- | --- |
| A | 9.14 / 17.7 | 10.68 / 17.7 | 10.33 / 13.9 | — |
| C2 | 9.11 / 16.0 | 10.83 / 16.0 | 10.93 / 15.0 | 0.997 / 1.014 / 1.058 |
| C3 | 9.23 / 20.3 | 10.86 / 20.3 | 10.89 / 15.5 | 1.011 / 1.017 / 1.054 |

Interleaving removes most of the drift between the two separate timing windows in
Section 6. The paired per-call ratio against A has a median of
1.0035 for C2 and
1.0032 for C3. On this machine A's p90 is already close to
10.74 ms at 30–60 dB, so these absolute values say nothing about the M2.

## A4. Arm C3: filter only where the EM tail is nonzero

C3 is C2 (c = 4, β = 1, nominal SNR > 30 dB), filtering only where the routed
EM-tail length is > 0. That means reference key 5 from 40 dB, reference keys 12/20
from 32.5 dB, and never at 31.25 dB. It was evaluated on fresh draws (seed
2026103121): 396 cells × 128 channels × 3 fits, with the main study's metrics and
20,000-draw block bootstrap. Arm A again reproduced the frozen receiver exactly
in every cell.

Mean-setting NMSE (dB) and differences:

| Scope | A | C2 | C3 | C2 − A [95% CI] | C3 − A [95% CI] | C3 − C2 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| Full grid (153) | -38.71 | -39.42 | -39.25 | -0.72 [-0.73, -0.70] | -0.54 [-0.55, -0.53] | +0.17 [+0.16, +0.19] |
| 30–60 dB (81) | -50.31 | -51.66 | -51.33 | -1.35 [-1.39, -1.32] | -1.02 [-1.04, -1.01] | +0.33 [+0.30, +0.35] |
| Off-grid SNR, grid RSR (45) | -45.71 | -46.82 | -46.18 | -1.11 [-1.17, -1.05] | -0.47 [-0.48, -0.46] | +0.64 [+0.58, +0.69] |
| 31.25 dB, all RSR (18) | -35.96 | -36.64 | -35.96 | -0.68 [-0.77, -0.60] | +0.00 [+0.00, +0.00] | +0.68 [+0.60, +0.77] |
| RSR 0 (66) | -30.11 | -32.60 | -31.36 | -2.48 [-2.56, -2.42] | -1.25 [-1.29, -1.21] | +1.24 [+1.17, +1.30] |
| RSR 8 (66) | -38.68 | -40.96 | -40.09 | -2.29 [-2.36, -2.22] | -1.41 [-1.43, -1.38] | +0.88 [+0.82, +0.94] |
| RSR 16 (66) | -40.96 | -41.02 | -41.06 | -0.06 [-0.07, -0.05] | -0.10 [-0.11, -0.09] | -0.04 [-0.05, -0.04] |

**Q1. Does C3 remove the > 1 dB losses at 31.25 dB? Yes.**
- C3 is identical to the table at 31.25 dB (difference exactly 0).
- On these fresh draws, C2 was > 1 dB worse than A in 4 cells at 31.25 dB
  (`L4_rsr12_snr31.25`, `random3to7_rsr12_snr31.25`, `random3to7_rsr20_snr31.25`, `random3to7_rsr16_snr31.25`).
- C3 has none.

| Cell | EM tail | C2 − A dB | C3 − A dB |
| --- | --- | --- | --- |
| `L2_rsr12_snr31.25` | 0 | +0.72 | +0.00 |
| `L4_rsr12_snr31.25` | 0 | +1.10 | +0.00 |
| `random3to7_rsr12_snr31.25` | 0 | +1.00 | +0.00 |
| `L2_rsr20_snr31.25` | 0 | +0.73 | +0.00 |
| `L4_rsr20_snr31.25` | 0 | +0.91 | +0.00 |
| `random3to7_rsr20_snr31.25` | 0 | +1.05 | +0.00 |
| `L2_rsr16_snr31.25` | 0 | +0.80 | +0.00 |
| `L4_rsr16_snr31.25` | 0 | +0.97 | +0.00 |
| `random3to7_rsr16_snr31.25` | 0 | +1.04 | +0.00 |

**Q2. Does C3 keep C2's gains elsewhere? No.**
- C3 is worse than C2 by more than 0.3 dB in 63 cells.
- All of them are at reference key 5 (RSR 0, 5 and 8) between 31.25 and 38.75 dB.
  There the receiver's EM tail is zero, so C3 stops filtering where C2 gained most.
- The worst is `L2_rsr0_snr38.75`, where C3 is +4.96 dB worse than C2.
- Elsewhere C3 ≈ C2. At RSR 16, C3 is slightly better because it skips 31.25 dB.

**Against the table (main-study limits, descriptive because post hoc):**
- C3: L1 -0.54 dB full grid and -1.02 dB at 30–60 dB.
  L2 worst grid setting +0.08 dB (`random3to7_rsr20_snr32.5`).
  L3: 0 settings with BER harm.
- On the same fresh draws, C2's worst grid setting is +0.08 dB, with
  0 BER-harm settings.
- BER is identical across A, C2 and C3 in every scope, and zero at 30–60 dB.

![C2 and C3 minus A](m2_timing/figures/followup_c3_vs_c2.png)

**Reading.**
- The 31.25 dB losses do not come from the filter strength. They come from the
  frozen receiver's routing at that point: global start, zero-length tail, and a
  30 dB table key. Removing the filter wherever the tail is zero fixes 31.25 dB at
  RSR 12/16/20, but also removes the large RSR 5 gains between 32.5 and 38.75 dB.
- On these draws, C2 is ahead of C3 by 0.17 dB over the full grid and
  0.33 dB at 30–60 dB.
- So whether C2 replaces the table still depends on the M2 timing (A2). C3 is the
  more conservative variant if you want no setting to lose to the table at all.
- A narrower variant that skips the filter only at the 31.25 dB mismatch, or a fix
  to that routing quirk, was not tested.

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

| Scope | A | C4 | C2 − A [95% CI] | C3 − A [95% CI] | C4 − A [95% CI] | C4 − C2 [95% CI] | C4 − C3 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full grid (153) | -38.62 | -39.31 | -0.70 [-0.72, -0.68] | -0.54 [-0.54, -0.53] | -0.70 [-0.72, -0.68] | +0.00 [+0.00, +0.00] | -0.16 [-0.18, -0.15] |
| 30–60 dB (81) | -50.22 | -51.54 | -1.32 [-1.35, -1.29] | -1.01 [-1.03, -0.99] | -1.32 [-1.35, -1.29] | +0.00 [+0.00, +0.00] | -0.31 [-0.33, -0.29] |
| Off-grid SNR, grid RSR (45) | -45.66 | -47.77 | -1.07 [-1.13, -1.01] | -0.46 [-0.47, -0.45] | -2.11 [-2.18, -2.05] | -1.05 [-1.08, -1.01] | -1.65 [-1.72, -1.59] |
| 31.25 dB, all RSR (18) | -36.04 | -40.70 | -0.67 [-0.77, -0.59] | +0.00 [+0.00, +0.00] | -4.66 [-4.79, -4.53] | -3.99 [-4.08, -3.88] | -4.66 [-4.79, -4.53] |
| RSR 0 (66) | -30.57 | -33.04 | -2.47 [-2.55, -2.40] | -1.24 [-1.28, -1.21] | -2.47 [-2.55, -2.40] | +0.00 [+0.00, +0.00] | -1.23 [-1.31, -1.17] |
| RSR 8 (66) | -38.68 | -40.93 | -2.26 [-2.33, -2.19] | -1.41 [-1.44, -1.39] | -2.26 [-2.33, -2.19] | +0.00 [+0.00, +0.00] | -0.84 [-0.90, -0.79] |
| RSR 16 (66) | -41.00 | -41.43 | -0.06 [-0.07, -0.04] | -0.10 [-0.11, -0.09] | -0.43 [-0.45, -0.41] | -0.37 [-0.39, -0.36] | -0.33 [-0.35, -0.32] |

**Q1. 31.25 dB: pass.**
- No 31.25 dB cell has C4 more than 1 dB worse than the table. On these draws C2
  had 3 such cells and C3 had 0.
- Where the fix adds the tail (RSR 12/16/20), C4 beats the table by
  3.4–9.0 dB, because the zero-tail fallback was costing that much.
- Where the fixed tail is still 0 (RSR 0/5/8), C4 equals C2.

| Cell | EM tail frozen → C4 | C2 − A | C3 − A | C4 − A [95% CI] | C4 − C2 |
| --- | --- | --- | --- | --- | --- |
| `L2_rsr5_snr31.25` | 0 → 0 | -1.03 | +0.00 | -1.03 [-1.67, -0.44] | +0.00 |
| `L4_rsr5_snr31.25` | 0 → 0 | -2.49 | +0.00 | -2.49 [-2.99, -2.00] | +0.00 |
| `random3to7_rsr5_snr31.25` | 0 → 0 | -2.12 | +0.00 | -2.12 [-2.60, -1.66] | +0.00 |
| `L2_rsr12_snr31.25` | 0 → 10 | +0.67 | +0.00 | -3.38 [-3.91, -2.84] | -4.05 |
| `L4_rsr12_snr31.25` | 0 → 10 | +1.03 | +0.00 | -7.53 [-7.90, -7.14] | -8.56 |
| `random3to7_rsr12_snr31.25` | 0 → 10 | +1.11 | +0.00 | -8.49 [-8.86, -8.12] | -9.60 |
| `L2_rsr20_snr31.25` | 0 → 10 | +0.76 | +0.00 | -5.23 [-6.31, -4.12] | -5.99 |
| `L4_rsr20_snr31.25` | 0 → 10 | +0.91 | +0.00 | -8.11 [-8.58, -7.62] | -9.02 |
| `random3to7_rsr20_snr31.25` | 0 → 10 | +1.02 | +0.00 | -8.84 [-9.26, -8.41] | -9.87 |
| `L2_rsr0_snr31.25` | 0 → 0 | -3.75 | +0.00 | -3.75 [-4.52, -3.04] | +0.00 |
| `L4_rsr0_snr31.25` | 0 → 0 | -3.29 | +0.00 | -3.29 [-3.76, -2.83] | +0.00 |
| `random3to7_rsr0_snr31.25` | 0 → 0 | -3.15 | +0.00 | -3.15 [-3.50, -2.78] | +0.00 |
| `L2_rsr8_snr31.25` | 0 → 0 | -0.48 | +0.00 | -0.48 [-1.05, +0.03] | +0.00 |
| `L4_rsr8_snr31.25` | 0 → 0 | -1.22 | +0.00 | -1.22 [-1.69, -0.80] | +0.00 |
| `random3to7_rsr8_snr31.25` | 0 → 0 | -2.82 | +0.00 | -2.82 [-3.23, -2.41] | +0.00 |
| `L2_rsr16_snr31.25` | 0 → 10 | +0.77 | +0.00 | -4.77 [-5.47, -4.05] | -5.55 |
| `L4_rsr16_snr31.25` | 0 → 10 | +0.98 | +0.00 | -8.17 [-8.62, -7.70] | -9.14 |
| `random3to7_rsr16_snr31.25` | 0 → 10 | +0.99 | +0.00 | -8.99 [-9.40, -8.57] | -9.98 |

**Q2. Identity elsewhere: yes.**
- Outside the 18 mismatch cells, C4 equals C2 exactly (max abs
  difference 0), so it keeps all of C2's gains.
- Grid results are therefore identical to C2's, because 31.25 dB is not a grid point.

**Against the table (descriptive, post hoc).**
- L1 -0.70 dB full grid and -1.32 dB at 30–60 dB.
- Worst grid setting +0.11 dB (`random3to7_rsr12_snr32.5`); worst over all 396
  settings +0.11 dB.
- BER-harm settings: 0 on the grid and 0 overall.
- BER is identical across arms in every scope.

![C2, C3 and C4 minus A](m2_timing/figures/followup_c4.png)

**Timing (cloud diagnostic only; the M2 run in A2 is pending and now includes C4).**
Same interleaved method, four arms, with 31.25 dB worlds added as a separately
reported scope that is outside the 10.74 ms limit scopes.

| Arm | Full grid p90 / max ms | 30–60 dB (all RSR) p90 / max ms | RSR 5 > 30 dB p90 / max ms | 31.25 dB (off-grid, not in limit) p90 / max ms | p90 ratio vs A (Full grid / 30–60 dB / RSR 5 > 30 dB / 31.25 dB) |
| --- | --- | --- | --- | --- | --- |
| A | 12.84 / 28.1 | 14.20 / 28.1 | 13.91 / 26.1 | 9.68 / 27.4 | — |
| C2 | 13.39 / 33.5 | 14.84 / 33.5 | 15.14 / 25.4 | 10.78 / 48.1 | 1.042 / 1.046 / 1.088 / 1.114 |
| C3 | 12.97 / 53.8 | 14.21 / 53.8 | 15.08 / 22.2 | 10.48 / 20.4 | 1.010 / 1.001 / 1.084 / 1.083 |
| C4 | 13.10 / 36.6 | 14.22 / 36.6 | 15.25 / 36.6 | 12.91 / 30.1 | 1.020 / 1.002 / 1.096 / 1.334 |

- This cloud run was much slower overall than the earlier one in A3 (A's
  full-grid p90 is 12.84 ms against
  9.14 ms),
  so only within-run comparisons mean anything.
- On grid worlds C4 does exactly C2's work, and the paired per-call median ratio
  against A is 1.0055.
- At 31.25 dB, C4 adds 10 EM steps at RSR 12/20. That is the same work the frozen
  receiver already does at 32.5 dB, so it adds no new worst case. RSR 12: C4 at 31.25 dB 10.55 ms vs A at 32.5 dB 11.65 ms. RSR 20: C4 at 31.25 dB 9.66 ms vs A at 32.5 dB 10.46 ms.

**Reading.**
- C4 keeps everything C2 gains and replaces C2's only weak point, the losses at
  31.25 dB, with a large gain. It is the best of the variants tested.
- Its adoption still hinges on the M2 timing (A2). It also changes the frozen
  routing, a receiver change rather than a filter change, so it would need the
  same freeze-then-test treatment as the main study before going into the paper.

## A6. Confirmation of C4 (frozen, new seeds)

C4 was frozen exactly as defined in A5 and tested once on new draws
(seed 2026110211, 396 cells × 128 channels × 3 fits). Nothing was selected on these
draws. Plan: [m2_timing/configs/confirm_c4.json](m2_timing/configs/confirm_c4.json).

| Limit (vs table) | Result | Verdict |
| --- | --- | --- |
| L1 full grid / 30–60 dB (≤ +0.3 dB) | -0.70 / -1.33 dB | pass |
| L2 worst grid setting (≤ +1.0 dB) | +0.07 dB (`random3to7_rsr12_snr32.5`) | pass |
| L3 grid settings with BER harm | 0 | pass |
| L4 runtime (absolute 10.74 ms on the M2) | — | pending (M2 run, A2) |
| Secondary: all 396 settings | worst +0.07 dB; 0 with BER harm | pass |

- At 31.25 dB C4 beats the table by 4.72 dB on average.
- Off-grid SNRs: -2.17 dB. RSR 0: -2.50 dB.
  RSR 8: -2.23 dB. RSR 16: -0.44 dB.
- Outside the 31.25 dB band, C4 is identical to C2: yes.

**Status:** C4 meets every accuracy and BER limit on confirmation data.
It replaces the table only once the M2 timing (A2) passes.
