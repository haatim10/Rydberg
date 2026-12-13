# Controller fix: preregistration

This file was committed on its own, after gates R1–R5 passed and before any new
arm was trained. No test NMSE has been computed for any new arm.

**Already known at this point (from the gates and Part A):**
- **Gradient balance:** under the current recipe at initialization, the 20 dB bin
  carries 53% of the gradient and the −10 dB bin 1%, a spread of 53× (18× at the
  trained L0). With `loss_balance`, the spread on a disjoint check sample is
  1.31–1.75× across the three seeds.
- **Fix 3 hypothesis refuted:** feature 5 does **not** level off at low SNR. Its
  stage-1 median rises from 0.32 at −5 dB to 0.59 at −10 dB. It is compressed
  (×2.1 per 5 dB at low SNR, against ×3.0 at high SNR) but not constant.

## Arms

| Arm | Definition |
|---|---|
| **L0** | Existing learned receiver: `results/tcom_pilot_em_20261018/checkpoints/context30/seed_{9101,9102,9103}/em_adaptive_best.pt`, reused. |
| **L3** | All three fixes: `loss_balance=True`, `path_mix='matched'`, `extra_noise_features=True`, `shrink_p=2`. Seeds 9101–9103. |
| **L3-no-fix1** | L3 with `loss_balance=False`. Checkpoint selection uses the plain stratum mean, because the fix is removed entirely. |
| **L3-no-fix2** | L3 with `path_mix='original'` (the original bank; validation uses the original 126 strata). |
| **L3-no-fix3** | L3 with `extra_noise_features=False` (8 inputs, 188 parameters). |
| **L3-p4** | L3 with `shrink_p=4`. |

**Run order** under the 8 h budget rule: L3, then the three ablations, then L3-p4.
At about 71 s per epoch, the projection is 15 runs × 20 epochs × about 85 s ÷ 4
parallel workers ≈ 2 h, so all arms are planned. Anything skipped will be reported.

**How the fixes are implemented** (`tcom_controller_fix_20261213/`):
- **Fix 1 (loss balance):** fixed per-SNR-bin weights w_b ∝ 1/‖∇ mean NLL of bin b‖,
  measured at the seed's initial model on 64 training cases per bin, and normalized
  to mean 1. The batch loss is Σ_i w_bin(i)·nll_i / B. The bin comes from the
  observable σ². Checkpoint selection uses the same weights over the validation
  strata means.
- **Fix 2 (path mix):** 2, 4 and U{3..7} paths in equal thirds, evenly over
  7 SNR × 3 references = 63 strata. The same mix is used for validation strata.
- **Fix 3 (noise features):** standardized log σ² and standardized
  log(mean|B|²/σ²), with constants taken from the training bank's observables.
  The network becomes 10 → 16 → 2, so 220 parameters instead of 188.
- **Unchanged:** seeds, sizes, epochs, optimizer, batch, masks, order, initializer,
  stages, the EM core and the 30/9 pilot split.
- **No truth:** none is used in training, validation or selection (gate R4).

## References on the same test cases

- **T:** the pilot-calibrated schedule, frozen as in
  `reports/pilot_calibrated_tau/selected_c.json` (SHA-256 `f446c6cc…`). It is not
  recalibrated. It applies only at SNR {−10, −5, 0, 5, 10, 15}, so it is absent at
  the 2.5 dB intermediate points of the figure grid.
- **T's calibration mix:** T was calibrated on the matched path mix (2, 4, U{3..7}).
  Because L3 is trained on that same mix, the L3-vs-T comparison is matched.
- **Classical baselines:** Sparse + EM (frozen per-setting configurations from
  `output/matched_receiver_nmse/protocol.json`), one-sweep HS-GS, and EM-GS
  (exact Rician EM, 100 updates).

## Test bank

- **Seed:** 20261213301 (new; a grep found no prior use).
- **Size:** 48 draws per path group (2, 4, U{3..7}), so 144 cases per setting.
- **Settings:** SNR {−10, −5, 0, 5, 10, 15} × reference {5, 12, 20} = 18 main
  settings. The 11-SNR, 2.5 dB-step grid at the three references (33 settings) is
  scored in the same single run, for the figure.
- **Pairing:** every arm sees identical 30-pilot observations.
- **Truth:** used only for test NMSE.
- **Timing:** the test runs once, after training and checkpoint selection for all
  arms are finished.

## Statistics

- **Primary:** the figure statistic. Pool error and energy within each path group
  and fit, convert to dB, and average equally. Paired differences between arms get
  a 95% bootstrap CI (2000 resamples of matched cases, stratified by path group).
- **Secondary:** paired per-trial median dB differences, with the same bootstrap.

## Success rule for L3 vs T (fixed now; primary statistic)

Let D = NMSE(L3) − NMSE(T) per setting.
- **"L3 beats T"** means D < 0 with the CI upper bound < 0.
- **"L3 worse than T by more than m"** means D > m with the CI lower bound > 0.

The outcome:
- **Clear win:** L3 beats T in ≥ 12 of 18 settings **and** is worse by more than
  0.2 dB in none.
- **Partial:** L3 beats T in 7–11 settings **and** is worse by more than 0.5 dB in none.
- **No win:** otherwise.

**Secondary questions** (no decision weight):
- L3 vs Sparse + EM from −10 to 5 dB: in how many of the 12 settings does L3 win or
  tie (CI includes 0)?
- L3 vs L0 at 10 and 15 dB: flag any loss larger than 0.1 dB.
- At −10 dB, does L3's controller c (median over stages and users) move toward the
  genie values (about 2.7 at reference 5, about 1.9 at reference 20)?

## Predictions

**P1.** Predicted L3 − T, averaged over the three references (dB; negative = L3 better):

| SNR | −10 | −5 | 0 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| predicted | −0.10 | −0.25 | −0.10 | −0.10 | −0.05 | 0.00 |

*Reasoning:*
- **What T already does:** T is already within one grid step of the genie constant,
  so L3 can only gain where per-case adaptation helps. In the pilot calibration test
  that was −5 dB (the controller beat every constant by 0.13–0.29 dB) and, at
  reference 5, 15 dB.
- **What the fixes add:** Fix 1 should move the low-SNR level toward the genie value.
- **Risk at high SNR:** Fix 1 cuts the 15–20 dB weight to about 0.04–0.12, so I expect
  no gain at 15 dB and a risk of a small loss against L0.

*Falsifier:* the mean of D over all 18 settings is ≥ 0, or the reference-averaged D
differs from the table above by more than 0.3 dB at 3 or more of the 6 SNRs.

**P2.** Outcome: **Partial.** The differences will mostly be 0.1–0.3 dB, close to
the CI width with 144 cases, so reaching 12 of 18 significant wins is unlikely.
*Falsifier:* the outcome is "Clear win" or "No win".

**P3.** Fix 1 (loss balance) matters most, measured as the mean over 18 settings
of NMSE(ablation) − NMSE(L3). Fix 3 matters least, because feature 5 already
carries the noise level.
*Falsifier:* L3-no-fix1 is not the ablation with the largest mean degradation.

**Direction of past errors.** Past predictions in this project erred in both
directions. They underestimated the learned parts (the adaptive-τ gain), and they
underestimated the controller's gap (oracle P1 failed high). I have not shifted
these predictions in either direction. Instead I anchored them on the closest
measured analogue: the T − L0 and genie − L0 differences in
`reports/pilot_calibrated_tau/results.json`.
