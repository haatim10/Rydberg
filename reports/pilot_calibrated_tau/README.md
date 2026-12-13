# Pilot-calibrated threshold schedule against the learned controller

**Question.** Does the learned Hankel controller still help once we compare it with
a well-tuned schedule that depends only on SNR and reference strength?

**Why we tested it.** The [oracle study](../oracle_tau/README.md) found that at
−10 dB SNR with a 5 dB reference, a single constant c chosen with the true channel
beat the learned receiver by 1.10 dB and edged out Sparse + EM. Here we choose that
constant **from pilots only** and test it on fresh channels.

## What we compared

1. **Learned receiver**: the original receiver with its three frozen 30-pilot fits.
2. **Pilot-calibrated c**: the same receiver and the same fits. Only the normalized
   shrinkage multiplier c in τ = c‖H‖_F/√q is replaced, by one value per
   SNR/reference setting, shared by all users, all ten stages and all three fits.
   The spectral initializer, Rician EM updates, learned step sizes and the
   controller's β are unchanged.
3. **Sparse + EM**: the frozen configurations from
   `output/matched_receiver_nmse/protocol.json`.

**Setup:** 32 elements, 3 users, 30 complex Gaussian input pilots, a reference fixed
across pilot slots, aggregate SNR, and reference strength relative to one user.
We tested SNR −10 to 15 dB in 5 dB steps at reference 5, 12 and 20 dB, with 2, 4 and
random 3–7 paths per user.

## How c was chosen (pilots only)

- **Protocol first.** [protocol.json](protocol.json) was written before any run. It
  records the grid, checkpoint hashes, sample counts and the two new seeds:
  calibration 20261213101 and test 20261213102. The old oracle bank was not reused.
- **Calibration data.** 48 fresh channels per path group (144 per setting), each
  with 30 input pilots plus 9 withheld pilots from the same channel. They were
  generated with `truth=False`, so no channel was loaded.
- **Selection.** For each of the 33 grid values (10⁻³ to 10², log-spaced) and the
  identity option, we estimated G from the 30 input pilots. We then scored the
  prediction of the 9 withheld magnitudes with the exact Rician negative
  log-likelihood, averaged that over the three path groups and three fits, and kept
  the lowest-scoring c.
- **Passthrough check.** Feeding the controller's own c through the override
  reproduced the original receiver exactly (maximum difference 0.0) on both the
  calibration and the test data.
- **Freeze.** The schedule was frozen in [selected_c.json](selected_c.json)
  (SHA-256 `f446c6cc…`) before the test set was scored. The test run records that
  hash in [test_run.json](test_run.json).
- **Test.** 48 fresh test channels per path group, so 144 matched cases per
  setting. Every method saw the same 30 pilot observations. True channels were used
  only to compute NMSE.

NMSE follows the existing figure: pool squared error and channel energy within each
path group and fit, convert to dB, then average equally. The intervals are 95%
bootstraps over matched test cases, stratified by path group.

For reference only, we also show a **genie constant c**: the single c that is best
on the *test truth*. It shows the most any constant schedule could do on this bank.
It is not a method.

## Results

![NMSE vs SNR](nmse_vs_snr.png)

In the lower panels, a value below 0 means the first-named method is better.

| Ref / SNR | c (pilot) | c (genie) | Learned | Calibrated | Sparse + EM | Genie constant† | Calibrated − learned | Calibrated − Sparse + EM | Learned − Sparse + EM |
|---|---|---|---|---|---|---|---|---|---|
| 5/-10 | 1.91 | 2.74 | 1.01 | 0.16 | 0.04 | -0.25 | -0.85 [-0.92, -0.78] | +0.12 [-0.02, +0.27] | +0.97 [+0.83, +1.12] |
| 5/-5 | 0.931 | 1.33 | -3.01 | -2.72 | -4.00 | -2.99 | +0.29 [+0.20, +0.38] | +1.28 [+1.13, +1.45] | +0.99 [+0.83, +1.18] |
| 5/0 | 0.649 | 0.649 | -8.80 | -8.96 | -10.07 | -8.96 | -0.16 [-0.30, -0.02] | +1.11 [+0.95, +1.28] | +1.27 [+1.10, +1.45] |
| 5/5 | 0.453 | 0.453 | -14.19 | -14.83 | -15.15 | -14.83 | -0.64 [-0.80, -0.49] | +0.32 [+0.15, +0.49] | +0.95 [+0.79, +1.13] |
| 5/10 | 0.316 | 0.316 | -19.72 | -20.18 | -19.37 | -20.18 | -0.45 [-0.61, -0.30] | -0.81 [-1.01, -0.60] | -0.35 [-0.54, -0.15] |
| 5/15 | 0.154 | 0.221 | -25.48 | -23.80 | -23.02 | -24.67 | +1.68 [+0.26, +2.53] | -0.79 [-2.35, +0.24] | -2.47 [-2.70, -2.22] |
| 12/-10 | 1.91 | 1.91 | -1.55 | -1.82 | -2.04 | -1.82 | -0.27 [-0.35, -0.18] | +0.22 [+0.14, +0.32] | +0.49 [+0.39, +0.59] |
| 12/-5 | 0.931 | 0.931 | -6.08 | -5.95 | -6.64 | -5.95 | +0.13 [+0.05, +0.21] | +0.69 [+0.57, +0.81] | +0.56 [+0.45, +0.66] |
| 12/0 | 0.649 | 0.649 | -10.77 | -11.00 | -11.39 | -11.00 | -0.22 [-0.36, -0.10] | +0.39 [+0.25, +0.54] | +0.62 [+0.50, +0.73] |
| 12/5 | 0.453 | 0.453 | -15.29 | -16.01 | -15.85 | -16.01 | -0.73 [-0.87, -0.59] | -0.16 [-0.32, +0.00] | +0.56 [+0.43, +0.70] |
| 12/10 | 0.221 | 0.221 | -20.55 | -21.02 | -19.86 | -21.02 | -0.47 [-0.57, -0.38] | -1.17 [-1.37, -0.97] | -0.69 [-0.87, -0.52] |
| 12/15 | 0.154 | 0.154 | -26.23 | -26.29 | -23.30 | -26.29 | -0.06 [-0.13, +0.01] | -2.99 [-3.22, -2.78] | -2.93 [-3.15, -2.73] |
| 20/-10 | 1.91 | 1.91 | -2.48 | -2.68 | -2.90 | -2.68 | -0.21 [-0.30, -0.12] | +0.22 [+0.10, +0.33] | +0.43 [+0.33, +0.52] |
| 20/-5 | 0.931 | 0.931 | -6.41 | -6.16 | -6.99 | -6.16 | +0.25 [+0.16, +0.34] | +0.83 [+0.72, +0.95] | +0.59 [+0.48, +0.69] |
| 20/0 | 0.649 | 0.649 | -10.63 | -10.64 | -11.29 | -10.64 | -0.01 [-0.14, +0.12] | +0.65 [+0.51, +0.79] | +0.66 [+0.56, +0.76] |
| 20/5 | 0.453 | 0.453 | -15.06 | -15.49 | -15.58 | -15.49 | -0.43 [-0.59, -0.26] | +0.09 [-0.08, +0.26] | +0.52 [+0.39, +0.63] |
| 20/10 | 0.221 | 0.316 | -20.22 | -20.45 | -19.55 | -20.49 | -0.24 [-0.39, -0.10] | -0.91 [-1.14, -0.67] | -0.67 [-0.83, -0.51] |
| 20/15 | 0.154 | 0.154 | -25.86 | -25.76 | -23.07 | -25.76 | +0.10 [+0.00, +0.20] | -2.69 [-2.96, -2.41] | -2.79 [-3.02, -2.56] |

NMSE is in dB. † The genie constant uses test truth and is a reference, not a
method. All values are in [results.json](results.json) and [table.md](table.md).

**Pilot calibration finds nearly the best constant.** It picked the same c as the
test-truth genie in 14 of 18 settings. In the other four it was one grid step off:
5/−10, 5/−5, 5/15 and 20/10.

## Answers

**1. How much of the 1.10 dB oracle gain did pilot-only calibration recover at −10 dB SNR, 5 dB reference?**
- **Gain on the fresh bank:** the calibrated schedule beat the learned receiver by
  **0.85 dB** [0.78, 0.92].
- **Against the oracle bank's 1.10 dB:** that is about **77%**. That figure compares
  two different banks.
- **On the same bank:** the genie constant would have gained 1.26 dB, so pilots
  recovered **67%** [64%, 71%] of the gain any constant could give here. The gap
  exists because the pilot score chose c = 1.91 instead of 2.74, and its curve is
  very flat near the minimum.
- **Against Sparse + EM:** the calibrated schedule is **level** with it
  (+0.12 dB [−0.02, +0.27], Sparse + EM nominally ahead). It does not edge it out
  the way the true-channel constant did.

**2. Who leads in the −5 to 0 dB band?**
- **Leader:** **Sparse + EM leads in all six settings**, by 0.39 to 1.28 dB over the
  calibrated schedule and 0.56 to 1.27 dB over the learned receiver.
- **At −5 dB:** the calibrated schedule is *worse* than the learned receiver at all
  three references, by 0.13 to 0.29 dB. The genie constant is no better, so this is
  where the learned controller's per-case choice helps.
- **At 0 dB:** the calibrated schedule is slightly better than the learned receiver
  at references 5 and 12 (0.16 and 0.22 dB), and level at reference 20.
- **Overall:** neither version of our receiver closes this band.

**3. Does the calibrated schedule keep the learned receiver's performance at 10 and 15 dB?**
- **At 10 dB: yes, and slightly better.** It is 0.24 to 0.47 dB ahead of the learned
  receiver at all three references.
- **At 15 dB: not fully.**
  - **Reference 12:** level (−0.06 dB [−0.13, +0.01]).
  - **Reference 20:** slightly worse (+0.10 dB [0.00, +0.20]).
  - **Reference 5:** clearly worse, by **1.68 dB** [0.26, 2.53].
- **Cause of the reference 5 loss:** a handful of 4-path cases became up to 12 dB
  worse. The median case changed by about 0, and 48% of cases got worse. Even the
  test-truth constant trails the learned receiver by 0.81 dB there. At 15 dB with a
  weak reference, a single constant cannot match the controller's per-case choice.
- **Against Sparse + EM:** both versions still lead it by 0.8 to 3.0 dB at 10 and
  15 dB.

## Bottom line

A pilot-tuned schedule based only on SNR and reference strength matches or beats
the learned controller in most settings:
- **Better** in 11 of 18 settings.
- **Level** in 2 (12/15 and 20/0).
- **Worse** in 5: all three −5 dB settings, 5/15, and 20/15 by 0.10 dB at the edge
  of its interval.

The learned controller therefore still earns its place in two spots: around −5 dB,
and at high SNR with a weak reference, where its per-case choice avoids rare large
failures.

The schedule does **not** overturn the low-SNR picture. Sparse + EM still leads from
−10 to 0 dB at references 12 and 20, and from −5 to 5 dB at reference 5. The best
case for the schedule is a tie with Sparse + EM at 5/−10.

## Files

Results:
- `protocol.json`: written before the run.
- `selected_c.json`: the frozen schedule, its passthrough check and the protocol hash.
- `calibration_scores.npz`: withheld Rician NLL for every setting, fit, candidate and path group.
- `test_errors.npz`: per-case squared errors for every arm, plus the genie grid.
- `test_run.json`: the frozen-schedule hash and the passthrough result.
- `results.json` and `table.md`: the table above.
- `nmse_vs_snr.png` and `.svg`: the figure.

Scripts, in run order:
1. `make_protocol.py`
2. `calibrate.py` (about 5 min on 4 cores)
3. `test_eval.py` (about 5 min)
4. `analyze.py`

All of them share `common.py`, which reuses the threshold override in
`scratch/oracle_tau/core.py`.
