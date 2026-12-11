# Paper 1: implementation and submission-readiness review

Reviewed 15 September 2026. Repository: `haatim10/Rydberg`, branch `paper1-review`, commit `739dba4` (also the head of `claude/new-paper-implementation-fs4ako` at inspection). This is newer than `main`. Manuscript checked against the implementation: `paper/thesisproj/haatim_thesisproj.tex`. The separate `paper/paper1` letter and earlier pasted manuscripts should not be assumed to describe this exact version.

## Assessment

The implementation and saved experiments support a useful, limited claim: selecting a Hankel rank from held-out amplitude measurements and exploiting spatial structure improves channel estimation in the tested sparse multipath settings. The improvement decreases as channel complexity increases. The current evidence does **not** establish that inserting the projection at every EM iteration is the source of that improvement, or that an effective-rank threshold is a universal design law.

I would correct the issues below before submission. This is not a finding that the central numerical gains are fabricated or that the solver is fundamentally broken. Several numerical claims reproduce correctly from saved data. The remaining problems concern experimental control, descriptions that do not match the code, statistical interpretation, and reproducibility. A code audit alone cannot establish literature novelty or predict acceptance.

## What the implementation actually does

The main structured solver is `rydberg_sim/track_b_proposed.py`.

1. `select_order_heldout` uses the final approximately 30% of pilot columns as validation data and the first approximately 70% for candidate fitting. This is a deterministic column split, not a shuffled split.
2. It tests candidate ranks from 1 to the Hankel rank cap. Each candidate runs a shortened structured estimator; validation scores compare predicted and observed magnitudes.
3. One scalar rank is selected for the channel matrix and applied to every user column. This is not separate rank selection for every user.
4. `hs_gs_auto` then starts a final fit using **all pilots**. The 30% are not permanently discarded from channel estimation.
5. At an active rank, `hs_gs` alternates the EM-GS update with Cadzow processing of each user’s spatial channel vector. The principal experiments use four Cadzow sweeps per application.
6. At the full rank cap, the implementation bypasses Cadzow, leaving the underlying EM-GS update sequence.

The inspected selector does not use the true channel or path count. Ground truth is used for evaluation. The ordinary geometric generator scales path gains to control expected power; this does not make every realization have identical power.

## Corrections required before submission

### 1. The placement experiment changes both placement and sweep count

Source: [placement experiment, lines 55–64](https://github.com/haatim10/Rydberg/blob/739dba4/scratch/p22_partD_placement.py#L55).

The interleaved configuration runs 100 EM iterations with four Cadzow sweeps after each iteration. The final-only configuration runs 100 EM iterations followed by **one** Cadzow sweep. Both share a rank selected using the interleaved candidate estimator.

Thus the claim in the manuscript that this comparison “isolates placement and nothing else” is incorrect. It compares two complete configurations with different structural processing budgets. Shared rank selection also does not establish that the selected rank is optimal for the final-only estimator.

**Required experiment:** compare interleaved and final-only versions with the same Cadzow sweep count per application, at least 1 versus 1 and 4 versus 4. Include plain EM-GS. Retain a shared-rank experiment to isolate placement conditional on rank; separately compare practical versions with each estimator’s own validation-based rank selection. Keep measurements, initialization, EM budget, noise, and evaluation statistic paired. Measure end-to-end runtime including rank selection. A compute-matched comparison is useful in addition, but answers a different question.

For the existing experiment, describe exactly the two configurations rather than calling it a pure placement ablation.

### 2. Similar aggregate accuracy is not identical estimates or demonstrated equivalence

I independently recomputed the following from the stored 1,800 paired placement trials. Positive gain means interleaving has lower squared error.

| SNR (dB) | Median gain of interleaving (dB) | Median distance between estimates / true-channel norm |
|---:|---:|---:|
| -5 | -0.081 | 0.545 |
| 0 | -0.164 | 0.266 |
| 5 | +0.034 | 0.134 |
| 10 | +0.010 | 0.071 |
| 15 | +0.054 | 0.040 |
| 20 | +0.168 | 0.022 |

These are different estimates. At -5 dB their median separation is approximately 55% of the true-channel norm, despite similar errors against that channel.

The widely quoted **+0.00349 dB** is the arithmetic mean of the **six per-SNR medians**. The mean of all trial-level dB gains is instead **-0.03243 dB**. Neither statistic implies that the estimators are identical.

The manuscript’s interval across six SNR summary values describes variation across those operating points; it is not a substitute for sampling uncertainty at a fixed operating condition. The saved per-SNR intervals are more informative: the interval excludes zero against interleaving at 0 dB and in its favor at 20 dB. These are pointwise intervals, not a simultaneous multiple-comparison guarantee.

**Required wording:** “The tested configurations have small aggregate performance differences, with SNR-dependent differences and distinct channel estimates.” To claim practical equivalence, specify a meaningful tolerance in advance and test equivalence with suitable paired uncertainty. Failing to establish a difference is not an equivalence test.

The final-only method clearly performs fewer projection operations, but “much cheaper” should be quantified by measured total runtime because the shared rank-selection procedure itself is expensive.

### 3. The manuscript’s SNR definition disagrees with the generator

Source: [noise calibration, lines 108–124](https://github.com/haatim10/Rydberg/blob/739dba4/rydberg_sim/calibration.py#L108). Manuscript: lines 293–294.

The code uses

\[
\sigma^2=\frac{c^2\sum_k\beta_k}{10^{\mathrm{SNR}_{\mathrm{dB}}/10}}.
\]

This is an aggregate multiuser signal-power convention. The manuscript calls SNR the **single-user** signal power divided by noise variance. For three equal-power users, the two conventions differ by **4.771 dB**. A code-labeled 5 dB corresponds to approximately 0.229 dB per user.

**Required correction:** define SNR using the convention actually simulated and consistently label figures and comparisons. Alternatively change the generator and regenerate results under an explicitly chosen per-user convention. Do not silently reinterpret the same plotted coordinates. Keep RSR’s single-user reference separately defined.

The user-count experiment also changes pilot count to maintain approximately constant pilot adequacy: `(K,P)=(2,13),(3,20),(4,27)`. Under aggregate SNR, changing K also changes noise variance. Its conclusion must be conditional on that joint experimental design.

### 4. The bounds and main estimator curves do not use the same channel draws

Sources: [main estimator experiment](https://github.com/haatim10/Rydberg/blob/739dba4/scratch/p12_partB.py#L79), [bound generator](https://github.com/haatim10/Rydberg/blob/739dba4/scripts/constrained_crlb_fast.py#L68), and `scratch/p14_fig1.py`.

The main estimator experiment uses trial identifiers `600000+t`. The fast bound script uses `t`, starting at zero. Both use 400 trials, but equal trial counts do not make them paired. Manuscript line 817 explicitly claims the same 400 realizations.

**Required correction:** either regenerate the bounds using the exact estimator worlds and matching aggregation, or describe independently sampled ensembles. The latter can still provide a valid ensemble reference, but not the claimed realization-level pairing.

Also preserve the limitation already stated in the manuscript: unbiased CRLB/CCRB expressions are reference curves, not unconditional NMSE lower limits for biased, rank-selected estimators. A small crossing of an ordinary CRLB does not establish a violation or an estimator bug. The inspected code does not by itself validate every theoretical regularity or identifiability assumption.

### 5. Use one clearly identified performance statistic for each claim

The headline **2.46–3.05 dB, averaging 2.68 dB** is reproducible. It refers to per-SNR **medians of paired trial-level dB improvements**, averaged over six SNR values.

The main plotted curves instead use the ratio of summed squared errors to summed channel powers. Their vertical improvement ranges from **2.325 to 2.962 dB**. Both can be reported; identify which one each sentence describes. The 2.68 number is not the average vertical separation of those curves.

This distinction matters more near failure. Independently recomputed path-count results are:

| Paths per user | Gain from ratio of sums (dB) | Median paired gain (dB) |
|---:|---:|---:|
| 2 | 7.043 | 7.833 |
| 4 | 3.556 | 3.833 |
| 6 | 1.792 | 1.994 |
| 8 | 1.038 | 1.200 |
| 10 | 0.577 | 0.614 |
| 12 | 0.266 | 0.267 |
| 14 | 0.046 | 0.107 |
| 16 | -0.117 | 0.000 |

The broad trend is supported: structural benefit declines as path count increases. However, the precise zero crossing depends on the statistic. Do not mix a ratio-of-sums calibration curve with median-gain validation targets without acknowledging and resolving that mismatch.

### 6. Effective rank has not been established as the best transferable predictor

Sources: `scratch/p22_score_p32.py` and `reports/p22/REPORT.md`.

The repository’s held-out comparison reports lower prediction error for normalized path count than for effective rank: primary MAE **0.342 versus 0.460 dB**, respectively. The limited held-out cells do not justify proclaiming either universally superior. They do rule out presenting the observed comparison as clear evidence of effective rank’s superiority.

All six evaluated held-out gains are positive. Consequently, predicting a positive gain for every case achieves 6/6 signs without detecting when the method becomes harmful. Sign accuracy on those cells is not a validated activation rule.

**Required work if retaining a threshold contribution:** use the same target statistic in calibration and validation; include held-out near-zero and negative-gain cases; quantify uncertainty in the crossing and predictor; separate changes in array size, pilot count, SNR, and iteration budget. State whether effective rank is computed from the true channel for retrospective explanation or estimated from observable data for receiver operation. A truth-based explanatory metric is not automatically a deployable selector.

Until then, present the effective-rank result as a descriptive, configuration-dependent observation.

### 7. Specify the implemented alternative channel models and stopping rule

Source: `scratch/trackD_partB9_sweeps.py`, particularly `sv_channel`, `sv_world`, and the trial loop.

The alternative channels use gains initially scaled as complex Gaussian variance `1/D`, followed by a whole-matrix rescaling to match the realized total power of a base geometric draw. The resulting model is not simply independent final path gains with variance one. The clustered construction also has explicit cluster/ray counts and bounded angle offsets. Document these transformations and distinguish an adapted receive-channel experiment from an exact reproduction of a cited paper.

The saved positive median gains reproduce: approximately **1.173 dB** for the clustered experiment and **0.963 dB** for the second model.

The different sample counts have an identifiable code explanation. The loop uses a **2,400-second budget**, with minimum 60 and maximum 1,000 trials. The two saved cells have 276 trials in 2,401.2 seconds and 266 trials in 2,400.8 seconds. These align with timed stopping; there is no need to speculate that missing trials were silently rejected by this outer loop. Report achieved counts and the stopping rule. Fixed trial counts would simplify reproduction across machines.

Separately, the main geometric channel generator rejects numerically ill-conditioned steering configurations. Its nominal angle distribution is therefore conditioned on those acceptance checks. Document this if making claims about difficult or densely packed paths.

### 8. The “no oracle” verification check is ineffective

Source: [verification script, lines 163–168](https://github.com/haatim10/Rydberg/blob/739dba4/trackB_hankel_emgs/verify_results.py#L163).

It extracts source text from the start of `select_order_heldout` to the start of `hs_gs`. However, `hs_gs` occurs earlier in the file. The resulting string is empty, so the absence-of-forbidden-symbols test passes vacuously. I checked that its sliced length is zero.

**Required correction:** inspect the function object or parse its syntax tree, and ensure a source slice is nonempty if retaining text-based checks. Prefer a behavioral check that changing evaluator-only truth metadata cannot affect rank selection. This is a defect in the verification test, not evidence that the current selector actually uses an oracle; the inspected selector uses measured inputs.

## How I would position Paper 1

The defensible contribution is a data-driven structural estimation procedure and a careful characterization of its benefits and limitations for the specified amplitude-observation receiver model. The evidence supports exploiting structure; it does not yet make interleaving the compelling novelty claim.

If a properly controlled final-only baseline retains nearly all the benefit, include it prominently and reconsider which estimator is the practical recommendation. A simpler result with strong controls is more credible than attributing the gain to a mechanism the experiments have not isolated.

Avoid universal claims about larger arrays, arbitrary channel distributions, exact recovery, EM monotonicity after heuristic projection, or a universal effective-rank cutoff unless separately established. Low Hankel rank alone should not be described as an exact characterization of every physical constraint of the unit-circle multipath model.

## Prioritized submission plan

1. Freeze the manuscript, scripts, raw results, and configuration manifests to one revision. Distinguish the thesis manuscript from the older letter.
2. Correct the SNR definition, bound-pairing statement, alternative-channel normalization, sample-count explanation, and all metric labels.
3. Run the controlled placement comparisons with matching per-application sweeps, paired data, and complete timing. Report both estimation accuracy and distance between estimates.
4. Use a consistent aggregation statistic for threshold calibration and validation. Add held-out failure and boundary cases if a predictive threshold remains a headline contribution.
5. Repair the ineffective verification test and consolidate figure generation so every plot can be traced to a named configuration and raw result file. Avoid scripts silently overwriting the same bound-result filename with different methods/configurations.
6. Rewrite the abstract and conclusion around what survives these checks. Then assess novelty against the closest published methods; implementation verification is necessary but not a novelty search.

## Verification performed and limits

I inspected the estimator, rank selector, channel/noise calibration, main experiment and plotting scripts, placement experiment, bound-generation provenance, alternative-channel experiments, predictor scoring, and relevant manuscript passages. I independently recomputed placement statistics, path-count gains, alternative-model median gains, and main-figure gains from committed result data. Derived numbers are saved in `paper1_code_audit_metrics.json` beside this review.

The focused pytest selection completed successfully: `test_em_gs.py`, `test_track_b_adapter.py`, `test_channel.py`, `test_calibration.py`, `test_forward.py`, `test_crlb.py`, and `test_report_corrections.py`. The local audit environment used NumPy 2.3.5 and SciPy 1.18.1, rather than the repository’s pinned NumPy 2.4.6 and SciPy 1.17.1. This is useful verification, not an exact pinned-environment reproduction.

I did not rerun all long Monte Carlo campaigns, independently verify every bound derivation, or perform a new literature search. Recomputing saved arrays validates their reported arithmetic, not independently how every saved array was originally generated. No repository source files were changed or pushed.
