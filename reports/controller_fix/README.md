# Controller fix: retrained learned controller vs the pilot-calibrated schedule

**Question.** With three training fixes, does a retrained controller (L3) clearly beat the
pilot-calibrated schedule (T)?

**Short answer.** L3 beats T in **16 of 18** settings, by 0.2–0.7 dB (2.3 dB at 5/15).
It loses at −10 dB with references 5 and 12, by +0.34 dB and +0.13 dB.
- **Preregistered rule:** the verdict is **"No win"**, by the letter of the rule. "Clear win" needs no
  loss larger than 0.2 dB, and 5/−10 is 0.34 dB worse with a CI excluding 0. "Partial" needs 7–11 wins,
  and L3 has 16. So the rule has no category for "16 wins and one 0.34 dB loss". I report the rule's
  outcome as written and do not reinterpret it.
- **Against L0:** L3 is better than the current learned receiver (L0) in 17 of 18 settings, by 0.3–1.2 dB.
  The exception is 5/−5, where it is level (+0.05 dB, CI includes 0).
- **Main caveat:** most of the gain comes from Fix 2, training on the test path mix (at most 7 paths).
  L0 was trained on up to 16 paths, and L3 was **not tested on 8–16-path channels** (see Recommendation).

The order of work followed the preregistration (`preregistration.md`, commit `073ac9f`):
1. Gates R1–R5 passed (commit `ea91e4f`).
2. The preregistration was committed alone.
3. All 15 training runs finished and checkpoints were selected (commit `2ebc57c`) before any test NMSE was computed.
4. The single test run then scored every arm together.

No channel truth is used in training, validation or checkpoint selection.

## Setup

- **Test bank:** new seed 20261213301. 48 channels per path group (2, 4, U{3..7} paths per user),
  144 matched cases per setting, at 32 elements, 3 users and 30 input pilots.
  - **Main table:** 18 settings (SNR −10…15 dB in 5 dB steps × reference 5, 12, 20 dB).
  - **Figure:** an 11-point SNR grid in 2.5 dB steps.
  - **Pairing:** every arm sees the same observations (a fingerprint of each setting's observations is
    stored in `results/tcom_controller_fix_20261213/test/test_run.json`).
- **Statistic:** the existing figure statistic (pool error and energy within each path group and fit,
  convert to dB, average equally). Paired differences get 95% bootstrap CIs (2000 resamples, stratified
  by path group). Per-trial median differences are in `table.md`.

**Arms.** All learned arms have 3 fits (seeds 9101–9103).

| Arm | What it is |
|---|---|
| L0 | Existing learned receiver (`context30` checkpoints), unchanged |
| L3 | Retrained with all three fixes |
| L3-no-fix1 / no-fix2 / no-fix3 | L3 without loss balance / without matched path mix / without extra noise features |
| L3-p4 | L3 with the sharper shrinker λ·λ⁴/(λ⁴+τ⁴) |
| T | L0 receiver with the frozen pilot-calibrated c (`reports/pilot_calibrated_tau/selected_c.json`, not recalibrated). Main SNRs only. |
| Sparse + EM, HS-GS (1 sweep), EM-GS | Frozen classical references |

**Matched path mix.** T was calibrated on the matched path mix (2, 4, U{3..7}). L3 now trains and
validates on the same mix, so the L3-vs-T comparison is matched. L0 was trained on half U{3..7}
and half fixed 2/4/8/12/16 paths.

**Budget.** Each training epoch takes about 70 s on one CPU core (77 s with validation). All 15 runs
(5 arms × 3 seeds) took 1.67 h of wall time on 4 workers, well inside the 8 h rule, so **nothing was
skipped**. The single test run took 3.5 min. These timings are for planning only.

## Part A — inventory and gates

**Inventory.** The original recipe lives in `tcom_pilot_em_20261018/`, and every recipe item was
confirmed from that code:

| Component | Location |
|---|---|
| Training loop | `training.py:100-160` |
| Loss | mean per-case withheld-pilot Rician NLL, `training.py:35-37` |
| Validation | `training.py:40-53` |
| Checkpoint selection | minimum val30, `training.py:149-156` |
| Data generator | `training_data.py:15-34` |
| Path mix | `training_data.py:18-23` |
| Recipe constants | `training_protocol.py:286-300` |
| Controller features | `sahure/model.py:59-69` |

The copy with the four flags is in `tcom_controller_fix_20261213/`, where `model.py`, `data.py` and
`train.py` hold the flags `loss_balance`, `path_mix`, `extra_noise_features` and `shrink_p`.
Nothing in `sahure/`, `rydberg_sim/` or the original training code was edited.

| Gate | Result | Threshold | Pass |
|---|---|---|---|
| R1 forward reproduction | Copied forward pass with the L0 weights: max rel diff **0.0** | < 1e-12 | ✓ |
| R2 recipe reproduction | One epoch, seed 9101, all flags off: training NLL rel diff 6.6e-9, val30 rel diff 4.8e-8, initial weights identical. The tiny gap is float32 summation order (macOS M2 vs Linux x86). | ≤ 1e-6 | ✓ |
| R3 liveness | `loss_balance`: bin weights 2.57 (−10 dB) to 0.04 (20 dB). `path_mix`: 5462/5461/5461 cases against the original mix's 8192 U{3..7} + 1638–1639 for each of 2/4/8/12/16 paths. `extra_noise_features`: input 8→10, **188→220 parameters**, output changes by rel 4.8e-4. `shrink_p`: p4 output differs from p2 by rel 0.15. | report | ✓ |
| R4 no truth | Grep finds no truth access in training, validation or selection. At runtime the loader reads only z, s, b, σ² and conditions. | pass | ✓ |
| R5 gradient balance | Per-SNR-bin gradient-share spread 53× → **1.31×** (seed 9101; worst of 3 seeds 1.75×) | ≤ 2× | ✓ |

**Fix 1: gradient share per SNR bin.** Measured on a fixed batch of 64 training cases per bin. The
"after" column is measured on a disjoint sample of the same size.

| SNR bin (dB) | −10 | −5 | 0 | 5 | 10 | 15 | 20 | spread |
|---|---|---|---|---|---|---|---|---|
| Loss share, current recipe (init) | .071 | .096 | .118 | .137 | .162 | .195 | .221 | — |
| **Gradient share, current recipe (init)** | .010 | .012 | .021 | .047 | .118 | .266 | .527 | **53×** |
| Gradient share, trained L0 | .043 | .075 | .032 | .145 | .217 | .026 | .462 | 18× |
| **Gradient share, L3 with loss balance** | .161 | .146 | .131 | .140 | .149 | .151 | .123 | **1.31×** |

The loss is nearly balanced already, but the gradient is not: the 20 dB bin sends 53 times more
gradient than the −10 dB bin. The weights are fixed per bin, w ∝ 1/‖∇ bin NLL‖ at each seed's initial
model, with mean 1. The bin comes from the observed σ², and no truth is used.

**Fix 3 hypothesis: refuted** (`features_vs_snr.png`). Feature 5, log1p(noise proxy / power of the
current estimate), does **not** level off at low SNR.
- **Stage-1 median by SNR:** 0.59 at −10 dB, 0.32 at −5, 0.13 at 0, 0.05 at 5, 0.016 at 10, 0.005 at 15, 0.002 at 20.
- **Shape:** it is compressed at low SNR (×1.9 per 5 dB, against ×3 at high SNR) but keeps rising.
- **New features:** standardized log σ² and standardized log reference-to-noise power are linear in SNR,
  as designed.

## Part C — training and checkpoint selection

Selected epoch (of 20) per seed 9101 / 9102 / 9103:

| Arm | Selected epoch | At last epoch? |
|---|---|---|
| L3 | 19 / 18 / 20 | seed 9103 |
| L3-no-fix1 | 20 / 20 / 20 | all three |
| L3-no-fix2 | 17 / 19 / 19 | no |
| L3-no-fix3 | 19 / 18 / 20 | seed 9103 |
| L3-p4 | 19 / 18 / 20 | seed 9103 |

**Possible under-training.** Six runs picked the last epoch, which could mean they were still
improving. The risk is small: the selection score changes by at most 0.006 nats between epochs 10 and 20
in every run (`fig_c_training_curves.png`, `training_curves.csv`), and the training NLL flattens
by epoch 10. The no-fix1 arm improves steadily but slowly, which is expected from its plain,
high-SNR-dominated loss.

## Part D — results

![NMSE vs SNR](fig_a_nmse_vs_snr.png)

*Top row: NMSE vs SNR. Bottom row: difference from T with 95% CIs (below 0 = better than T).*

**Main table** (figure statistic, dB; differences with 95% CI). The full table, with EM-GS, all
ablations and per-trial medians, is in `table.md`.

| Ref/SNR | L0 | **L3** | L3-p4 | T | Sparse+EM | HS-GS | **L3 − T** | L3 − L0 | L3 − Sparse+EM |
|---|---|---|---|---|---|---|---|---|---|
| 5/−10 | 0.94 | 0.43 | 0.47 | 0.09 | −0.10 | 3.54 | **+0.34 [+0.28, +0.40]** | −0.50 [−0.60, −0.41] | +0.53 [+0.39, +0.67] |
| 5/−5 | −3.05 | −2.99 | −2.82 | −2.75 | −4.28 | −0.48 | −0.24 [−0.33, −0.16] | +0.05 [−0.01, +0.11] | +1.28 [+1.11, +1.48] |
| 5/0 | −8.95 | −9.42 | −9.68 | −8.99 | −10.14 | −7.52 | −0.43 [−0.52, −0.34] | −0.47 [−0.57, −0.38] | +0.72 [+0.55, +0.89] |
| 5/5 | −14.19 | −15.28 | −15.60 | −14.75 | −15.10 | −14.38 | −0.53 [−0.63, −0.43] | −1.09 [−1.20, −0.98] | −0.18 [−0.36, −0.01] |
| 5/10 | −19.64 | −20.62 | −20.92 | −20.02 | −19.30 | −20.28 | −0.60 [−0.79, −0.46] | −0.99 [−1.14, −0.85] | −1.32 [−1.52, −1.12] |
| 5/15 | −25.40 | −25.68 | −25.97 | −23.41 | −22.99 | −25.70 | −2.27 [−3.47, −0.83] | −0.28 [−0.38, −0.18] | −2.69 [−2.92, −2.46] |
| 12/−10 | −1.03 | −1.33 | −1.28 | −1.46 | −1.87 | 1.47 | **+0.13 [+0.05, +0.20]** | −0.30 [−0.37, −0.23] | +0.53 [+0.41, +0.65] |
| 12/−5 | −5.53 | −5.83 | −5.77 | −5.35 | −6.21 | −3.79 | −0.48 [−0.56, −0.40] | −0.30 [−0.37, −0.24] | +0.38 [+0.27, +0.49] |
| 12/0 | −10.27 | −10.97 | −11.14 | −10.34 | −10.88 | −9.67 | −0.62 [−0.70, −0.54] | −0.70 [−0.79, −0.61] | −0.09 [−0.21, +0.03] |
| 12/5 | −14.84 | −16.00 | −16.25 | −15.39 | −15.35 | −15.43 | −0.62 [−0.69, −0.54] | −1.17 [−1.29, −1.06] | −0.66 [−0.80, −0.52] |
| 12/10 | −20.05 | −21.06 | −21.32 | −20.39 | −19.41 | −20.72 | −0.67 [−0.73, −0.60] | −1.01 [−1.11, −0.91] | −1.65 [−1.83, −1.48] |
| 12/15 | −25.74 | −26.13 | −26.36 | −25.72 | −22.93 | −25.97 | −0.42 [−0.46, −0.36] | −0.39 [−0.48, −0.31] | −3.21 [−3.44, −2.98] |
| 20/−10 | −2.44 | −2.88 | −2.87 | −2.65 | −2.87 | −0.62 | −0.23 [−0.31, −0.16] | −0.44 [−0.51, −0.38] | −0.01 [−0.13, +0.10] |
| 20/−5 | −6.41 | −6.76 | −6.83 | −6.13 | −6.95 | −4.81 | −0.63 [−0.71, −0.55] | −0.34 [−0.39, −0.30] | +0.19 [+0.07, +0.30] |
| 20/0 | −10.74 | −11.39 | −11.66 | −10.68 | −11.24 | −10.28 | −0.71 [−0.78, −0.63] | −0.65 [−0.74, −0.57] | −0.15 [−0.28, −0.02] |
| 20/5 | −15.09 | −16.23 | −16.52 | −15.58 | −15.53 | −15.68 | −0.65 [−0.72, −0.57] | −1.13 [−1.24, −1.02] | −0.70 [−0.85, −0.54] |
| 20/10 | −20.20 | −21.21 | −21.50 | −20.49 | −19.49 | −21.04 | −0.72 [−0.80, −0.64] | −1.01 [−1.11, −0.92] | −1.72 [−1.90, −1.53] |
| 20/15 | −25.88 | −26.28 | −26.59 | −25.83 | −22.98 | −26.03 | −0.45 [−0.51, −0.40] | −0.41 [−0.48, −0.34] | −3.31 [−3.52, −3.10] |

**5/15 outlier.** The −2.27 dB at 5/15 comes mostly from the T outlier cases already seen in the pilot
report (a few 4-path cases where the fixed c fails). The per-trial median L3 − T there is −0.41 dB.

### Ablations: which fix mattered

Mean over the 18 settings of NMSE(ablation) − NMSE(L3); positive = removing the fix hurts:

| Removed | Mean change | Pattern |
|---|---|---|
| Fix 1 (loss balance) | +0.04 dB | Helps only at −10 dB (+0.17 at ref 5) and a little at −5 dB with ref 20; negligible elsewhere |
| **Fix 2 (matched path mix)** | **+0.24 dB** | Worth 0.2–0.5 dB from 0 dB upward. At −10 dB, removing it *helps* (−0.09 dB at refs 5 and 12). |
| Fix 3 (noise features) | +0.05 dB | About +0.1 dB at −10 dB; mixed (−0.12 to +0.22) at high SNR |

- **Interaction:** no-fix2 (Fix 1 + Fix 3 on the original mix) is still 0.3–0.8 dB better than L0 from
  0 to 10 dB (about level at 15 dB). Fixes 1 and 3 together clearly matter on the original mix, even though removing either one
  from L3 costs little. This design cannot split that further; single-fix arms would be needed.
- **L3-p4 (sharper shrinker):** better than L3 by 0.18–0.32 dB from 0 dB upward, level at −10 dB, and
  0.06–0.18 dB worse at −5 dB. L3-p4 beats T in 15 of 18 settings, but it too loses at 5/−10
  (+0.38 dB) and 12/−10 (+0.18 dB).

### Controller c

![controller c](fig_b_controller_c.png)

## Verdict (preregistered success rule)

**No win.** L3 beats T in 16 of 18 settings (CI excludes 0). It is worse than T by more than 0.2 dB in
one setting (5/−10: +0.34 dB [+0.28, +0.40]) and by more than 0.5 dB in none. That one setting rules
out "Clear win". The 16 wins exceed the 7–11 range of "Partial". By the rule as written, the outcome
is "No win".

In plain terms: L3 is clearly better than T almost everywhere. Its one remaining weakness is the
lowest SNR with a weak or medium reference. There T's larger fixed c (1.91) still wins.

**Secondary questions** (no decision weight):
- **L3 vs Sparse + EM, −10 to 5 dB:** L3 wins or ties in **6 of 12** settings (4 wins, 2 ties). It
  wins at 5/5, 12/5, 20/0 and 20/5, and ties at 12/0 and 20/−10. It loses the other 6, by 0.19–1.28 dB,
  mostly at −10 and −5 dB. The worst loss is at 5/−5 (+1.28 dB). L0 won none of these 12 against
  this test bank's Sparse + EM.
- **L3 vs L0 at 10 and 15 dB:** no regression. L3 is better in all 6 settings, by 0.28–1.01 dB, so no
  flag is needed.
- **L3's c at −10 dB:** it moves only slightly toward the genie, and only at reference 5.

  | Reference | L0 | L3 | Genie constant |
  |---|---|---|---|
  | 5 dB | 1.33 | 1.58 | 2.74 |
  | 12 dB | 1.38 | 1.43 | 1.91 |
  | 20 dB | 1.43 | 1.37 | 1.91 |

  At reference 20, c moves the wrong way. The low-SNR plateau of c is mostly still there. This matches
  where L3 still loses to T.

## Predictions

**P1 (L3 − T, averaged over references): did not hold.** It failed on the "misses by more than
0.3 dB at 3 or more SNRs" falsifier: 4 of 6 SNRs missed.

| SNR (dB) | −10 | −5 | 0 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| Predicted | −0.10 | −0.25 | −0.10 | −0.10 | −0.05 | 0.00 |
| Observed | **+0.08** | −0.45 | **−0.59** | **−0.60** | **−0.66** | **−1.05** |

- **Size:** the gains from 0 dB upward were about 0.5 dB larger than predicted.
- **Direction at −10 dB:** the sign was wrong; L3 is slightly worse there, not better.
- **Same error as before:** I again underestimated what retraining a learned component would achieve at
  mid and high SNR, and overestimated how much the loss balance would fix at low SNR.

**P2 (outcome "Partial"): did not hold.** The outcome is "No win". This is not because L3 is weak: it
won 16 settings, more than the 7–11 that "Partial" allows. The single 0.34 dB loss at 5/−10 is what
blocks "Clear win".

**P3 (Fix 1 matters most): did not hold.** Fix 2, the matched path mix, matters most (+0.24 dB mean).
Fix 3 is next (+0.05 dB), and Fix 1 matters least (+0.04 dB), although Fix 1 is the one that helps
most at −10 dB.

## Recommendation

L3 is a real improvement over L0, and the preregistered verdict against T is still "No win", so L3
should not simply replace L0 in the letter yet.

**The main problem is the path mix.** Most of L3's gain comes from training on the same path mix the
test uses (at most 7 paths per user). L0 was trained to also handle 8, 12 and 16 paths, and that
range was not tested here.
- **Before swapping L3 into the letter:** check it on 8–16-path channels. If it holds up there, it can
  replace L0. If not, the gain is specialization and must be described as such.

**For the paper's claim:** the pilot-calibrated schedule can be presented as the simple way to apply
the same withheld-pilot principle (one c per SNR and reference, chosen from withheld pilots).
- **The controller earns its place** where it beats that schedule: −5 to 15 dB.
- **The remaining weakness** is the −10 dB, weak-reference corner. There the controller's c still
  levels off near 1.4–1.6 against a genie value near 2.7, and loss balancing did not remove that.

**What would most likely fix it:**
- **Change the parametrization:** let the controller output a correction around an SNR-indexed base c
  (for example T's value), or raise the c floor at low SNR, instead of further reweighting the loss.
- **Adopt the sharper p = 4 shrinker:** it adds 0.2–0.3 dB from 0 dB upward at no cost in parameters.

Neither change is implemented here.

## Files

- **Code:** `tcom_controller_fix_20261213/`
  - copied model, data and training code: `model.py`, `data.py`, `train.py`
  - gates: `gates.py`
  - training queue: `queue.py`
  - single test run: `evaluate.py`
  - analysis: `analyze.py`
  - feature plot: `features_plot.py`
- **Checkpoints and logs:** `results/tcom_controller_fix_20261213/`
  - `checkpoints/<arm>/seed_<seed>/{best,latest}.pt` plus `history.*` and `status.json`
  - `test/test_errors.npz` (per-case errors and controller c) and `test/test_run.json`
  - `queue_log.json`
- **Report:** `reports/controller_fix/`
  - this README and `preregistration.md`
  - `results.json`, `table.md`, `gates.json`, `gradient_balance.json`
  - figures: `fig_a_nmse_vs_snr`, `fig_b_controller_c`, `fig_c_training_curves`, `features_vs_snr`
  - `training_curves.csv`
