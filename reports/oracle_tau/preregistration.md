# Oracle-τ diagnostic: preregistration

Written and committed before any oracle (genie) run. Gates G1–G3 have passed
(`reports/oracle_tau/gates.json`, not committed with this file). At this point the
only NMSE values seen are the ones Fig. 2 already shows: the learned receiver and
the baselines, plus the large-c and β = 0 endpoint runs from gate G3. No oracle c
has been evaluated.

"Genie" arms choose τ using the true channel. They are diagnostics, never methods.

## Fixed analysis definitions

- **Realizations:** the Fig. 2 bank (test seed 20261211082, 48 draws for each of the
  path settings 2, 4 and U{3..7}, so 144 per setting). Settings: SNR ∈ {−10, −5, 0,
  5, 10, 15} dB × reference ∈ {5, 20} dB.
- **Per-trial value:** d = 10·log10(‖Ĝ − G‖²_F / ‖G‖²_F).
- **Table statistic (same as Fig. 2):** pool error and energy within each path
  setting (and fit), convert to dB, then average equally over path settings and fits.
- **Grid:** c = τ/s takes 33 log-spaced values in [1e-3, 1e2], plus "identity"
  (filter skipped, so filtered = dc for that user). Edge rule as in the prompt:
  count picks at c = 1e-3 or c = 1e2.
- **O-best:** for each realization, the minimum over O-fix, O-real, O-user,
  O-stage and O-grad (where run). The filter probes (F-p4, F-hard) and L are not
  included.
- **Primary decision population:** receiver seed 0 (fit 9101), restricted to the
  100-realization O-grad subset (local draws 0–32 for 2 paths, 0–32 for 4 paths,
  0–33 for random paths). On this subset O-best has all five oracle arms.
- **Secondary (robustness) population:** all 144 realizations and all three fits,
  with O-best⁻ = O-best without O-grad. A realization's value is its dB value
  averaged over the fits. I report it beside the primary population. If it
  disagrees with the primary verdict, I flag that, but the primary verdict stands.
- **Differences and intervals:** D = d_A − d_B for each realization. The statistic
  is median(D). The 95% CI comes from 2000 bootstrap resamples of realizations,
  stratified by path setting, using percentiles, with numpy seed 12345.
- **"A beats B by ≥ m":** median(D_{A−B}) ≤ −m **and** the CI's upper end is < 0.
  **"A beats B":** the same with m = 0.

## Decision rule (8 settings: SNR ≤ 5 dB × reference 5 and 20 dB), checked in order

1. **Controller-limited:** O-best beats Sparse + EM by ≥ 0.2 dB, **and** L does
   not beat Sparse + EM.
2. **Both:** O-best beats L by ≥ 0.3 dB, **and** O-best does not beat Sparse + EM
   by ≥ 0.2 dB.
3. **Filter-limited:** neither of the above.

The overall verdict needs ≥ 5 of 8 settings to agree; otherwise it is "mixed",
with the pattern described. A setting where L already beats Sparse + EM falls
through to category 3 under the literal rule. I will flag any such setting rather
than relabel it.

## Predictions

Predicted values are per-trial medians on the primary population, averaged over
the two reference strengths unless a reference is named.

**P1. `L − O-best` gap (dB, positive means the genie is better):**

| SNR | −10 | −5 | 0 | 5 |
|---|---|---|---|---|
| predicted | 0.6 | 0.5 | 0.4 | 0.3 |

Underneath this: O-real (one c per realization) gains little over L, about 0.0–0.3
dB, and L may beat O-real at some settings because L varies c across stages and
users. Most of O-best's gain comes from O-grad and O-stage.
*Falsifier:* the mean of the four observed gaps is > 1.0 dB (the controller is far
from optimal) or < 0.2 dB (it is essentially optimal even against a 30-parameter
genie).

**P2. Sign of `O-best − Sparse+EM` (positive means Sparse + EM is still better):**

| SNR | −10 | −5 | 0 | 5 |
|---|---|---|---|---|
| ref 5 dB | + | + | + | + |
| ref 20 dB | − (small) | + (≈0) | + | + |

The reasoning: Fig. 2's L − Sparse lead is about 0.9–1.1 dB at ref 5 and about
0.45–0.7 dB at ref 20. Subtracting my P1 gap leaves Sparse + EM ahead everywhere
except, narrowly, ref 20 at −10 dB.
*Falsifier:* O-best beats Sparse + EM (CI excludes 0) in ≥ 3 of the 4 ref-5 settings.

**P3. Lowest NMSE at low SNR among O-best, F-p4 and F-hard:** O-best, because it
is a minimum over five arms including O-grad. Among the like-for-like probes,
F-p4 lands within 0.15 dB of O-real, and F-hard is worse than O-real by more than
0.2 dB.
*Falsifier:* F-p4 or F-hard has a lower median NMSE than O-best in any of the 8
low-SNR settings.

**Predicted verdicts:**
- **Ref 5, SNR −10 to 0 dB:** "Both" (O-best beats L by ≥ 0.3 dB but still trails
  Sparse + EM).
- **5 dB SNR:** "Filter-limited".
- **Ref 20, −10 and −5 dB:** borderline between "Both" and "Filter-limited".
- **Overall:** I expect "Both" or "mixed".

## Correcting for the project's known bias

Past predictions in this project consistently underestimated what learned
components work out on their own. Examples: the adaptive τ beat the fixed schedule
by 1.81 dB; adaptive β turned out irrelevant, meaning the controller had found a
saturated gate; and the sparse warm start did not help the learned stages. I
corrected for this in three ways:

1. I predict that the 1-D genies (O-fix, O-real) are close to L, or worse, rather
   than clearly better.
2. I attribute the predicted controller gap to the high-dimensional genies, which
   use the truth with many degrees of freedom. A gap that comes only from O-grad
   says less about a realistic controller than a gap that also shows up in O-real
   and O-user.
3. My uncorrected guess for P1 was about 1.0 / 0.8 / 0.6 / 0.4 dB. I scaled it
   down by about 40%.

Gate G3 also showed that the trained gate β is about 0.999 at every stage, so each
stage's output is almost entirely the filtered branch. That makes τ the only
structural degree of freedom that remains, which slightly raises my prior that a
genie τ matters. I left the corrected numbers above unchanged.
