## Matched observations and declared computation

Every method receives the same **$Z,S,B,v$** and physical channel cases.

| Method family | Online work in this comparison |
|:---|:---|
| EM-GS | 100 EM updates |
| HS-GS, GDAP, Fast GDAP | 25 updates per candidate rank; 100 final updates |
| Learned receiver | Ten learned stages in this SNR range |
| Sparse + EM | Frozen outer/inner budgets and penalty policy |

Rank-based methods use **one Hankel sweep** and Rician rank selection.

$N=32$, $K=3$, $P=30$; **128 channels per setting**.

::: notes
**Main point.** All methods see the same estimation problem and available
information. Their complete computational costs are reported separately.

**What to say.** The array has 32 elements and three users. Every estimator
receives the same 30-pilot magnitude block, realized pilot matrix, known
reference and noise variance. The physical channel and noisy observations
are paired across methods. The underlying spectral starting channel is
shared, although the subsequent algorithms use different updates.

The focused experiment has six SNR values, minus ten, minus five, zero,
five, ten and fifteen dB. Each is combined with three reference strengths,
five, twelve and twenty dB, and three path regimes: two paths per user,
four paths per user, or an independently drawn three-to-seven count per
user. This gives 54 conditions, with 128 channels each.

There are 1,152 independent physical channels across the nine
reference/path groups. These channels are reused across SNR with a
changed noise scale, giving 6,912 coupled SNR cases. Neither the reused
SNR cases nor the three trained models create additional independent
physical channels. The negative-SNR extension was frozen separately.

The three rank-based methods each select their own rank from one through
sixteen. They fit on 21 pilots and validate on nine using Rician likelihood,
with 25 updates per rank. They then restart and refit on all 30 pilots
for 100 updates. Each uses one Hankel sweep per update. EM-GS uses
100 final updates without rank selection.

This HS-GS control differs from the historical manuscript default, which
used four sweeps and amplitude-based rank validation. State the displayed
variant explicitly. GDAP and Fast GDAP are affine multiuser adaptations
of the ISIT algorithms, with the known reference inside the magnitude.
They are not reproductions of the ISIT paper's original noiseless setup.

The learned method uses its ten-stage core throughout this focused range.
Sparse + EM retains its frozen, condition-selected outer and inner
iteration counts and noise-scaled penalty. These two methods do not
share the classical 100-update rank-search budget. Counting an EM stage,
a proximal iteration and a Hankel sweep as identical operations would
misrepresent their costs. The later runtime slide addresses this.

**Likely question.** Does the sparse estimator get true angles or path
counts? No. It has a fixed dictionary and a sparsity preference, but no
oracle support, angles, channel norm or path count.

**Transition.** With the information and budgets stated, we can interpret
the performance curves without treating the comparison as an isolated
test of just one mathematical ingredient.

**Sources.** Frozen November 2 main and negative-SNR comparison protocols;
the learned-receiver presentation manifest and underlying condition summaries.
:::

## Channel error from $-10$ to $15$ dB

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.64\textheight,keepaspectratio]{assets/final_results_main_nmse.pdf}
\end{center}
~~~

**Sparse + EM leads at low SNR; Hankel methods become stronger as SNR rises.**

~~~{=latex}
{\scriptsize Path-regime means; lower is better. Learned curve: mean scores of three fits, not an ensemble.}
~~~

::: notes
**Main point.** Spatial regularization improves estimation, but the best
choice depends on the operating regime. The learned receiver does not
win every comparison.

**How to read the plot.** The horizontal axis is nominal input SNR and
the vertical axis is channel NMSE in dB; lower curves indicate less
normalized channel error. Each panel fixes reference strength. The shaded
part marks negative SNR. Markers are measured SNR points; straight lines
only connect them.

Within each path/reference/SNR condition, NMSE is ten times the base-ten
logarithm of total squared channel error divided by total channel energy
over 128 channels. Each plotted value then averages the three path-regime
dB scores equally. This is not a pooled energy ratio across regimes.
The learned curve additionally averages scores from three frozen fits;
their channel predictions are not combined.

**What the results show.** Sparse + EM has the lowest reference-averaged
NMSE at minus ten, minus five, zero and five dB in this focused view.
At minus ten dB, its reference-averaged score is minus 1.64 dB, compared
with minus 0.94 dB for the learned receiver, plus 1.48 dB for HS-GS
and plus 5.36 dB for EM-GS. Thus the learned method improves over the
matched HS-GS control by about 2.42 dB here, while Sparse + EM remains
about 0.70 dB better than the learned method.

At zero dB, the reference-averaged scores are minus 10.86 dB for
Sparse + EM, minus 10.05 dB for the learned receiver and minus 9.19 dB
for HS-GS. At fifteen dB, the ordering changes: HS-GS gives minus
26.04 dB, the learned receiver minus 25.62 dB and Sparse + EM minus
23.02 dB. The learned method is about 2.60 dB better than Sparse + EM
there, while HS-GS remains about 0.42 dB better than the learned method.
These reference averages summarize the panels; they are not additional
independent experiments or confidence statements.

The Rician HS-GS advantage over the adapted amplitude-based methods is
most apparent with a weak reference in noisier conditions. With a
stronger reference and higher SNR, their curves can be close. GDAP and
Fast GDAP have different operations even where their plotted scores
overlap. This is a comparison of complete configured algorithms, not a
controlled likelihood-only ablation.

**Contribution interpretation.** The learned core offers a compact,
fixed-depth way to adapt spatial filtering, with clear gains over
unstructured EM-GS and some gains over hard filtering in noisy regimes.
The plot does not establish universal superiority or isolate why any
particular comparator wins.

**Important scope.** The complete receiver equals its adaptive core
on all 54 conditions shown. No high-SNR recovery benefit is being
demonstrated by this plot.

**Likely question.** Why keep Sparse + EM in the comparison if it wins?
It is an informative structural counterpart using the same observations.
Its performance shows that the structural preference matters and prevents
an overstated claim about the learned or grid-free design.

**Sources.** Audited main and negative-SNR condition summaries, rechecked
against the November 2 learned-receiver plotted-values file. Numerical
values and plotting code are retained with the presentation source.
:::

## The learned gain depends on the channel regime

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.64\textheight,keepaspectratio]{assets/final_results_subgroups.pdf}
\end{center}
~~~

**Learning helps several noisier, richer-path cases; hard filtering can still win.**

::: notes
**Main point.** The path-averaged curves hide meaningful differences.
These contrasts show when the learned core improves over the matched
one-sweep HS-GS control.

**How to read the plot.** Rows give the path regime, columns give the
known reference strength, and panels fix SNR at zero and fifteen dB.
Each number is HS-GS NMSE minus learned-receiver NMSE, both in dB.
A positive number means the learned result has lower channel error;
a negative number means HS-GS has lower channel error. This is a
difference between condition scores, not a percent improvement.

Every cell uses the same 128 physical channels for both estimators.
The learned score averages its three separately scored fits. We do not
count this as 384 independent channels. The displayed differences are
descriptive; this slide does not show confidence intervals or establish
statistical significance for every small contrast.

At zero dB and a five-dB reference, the learned improvements are about
0.92, 1.86 and 1.59 dB for the two-path, four-path and random three-to-seven
path regimes. At twelve and twenty dB reference strength, it still
improves the four-path and random-path conditions, while HS-GS is
slightly better in the two-path conditions.

At fifteen dB, HS-GS is better in all two-path and four-path conditions
shown. The learned receiver improves the random three-to-seven path
condition at twelve- and twenty-dB reference strength by approximately
0.74 and 0.72 dB, respectively. It is worse by about 0.57 dB in that
same path regime with the weaker reference.

**Interpretation.** A small path count can make a hard low-rank model
particularly effective when the measurements are sufficiently informative.
Adaptive smooth filtering can help when useful and noisy modes are
harder to separate. This is a plausible explanation consistent with
the pattern; the heatmap alone does not prove that mechanism or isolate
the effects of filtering, stage count and learned relaxation.

**Likely question.** Does the controller always learn to turn off an
unhelpful filter? No. It learns from a finite distribution and predictive
loss. Its learned settings can remain suboptimal in some conditions.
The counterexamples here are part of the empirical result.

**Transition.** We should now test the separate hypothesis that dictionary
misalignment is the main reason Sparse + EM loses at higher SNR.

**Sources.** The audited November 2 main comparison condition summaries
for SNR zero and fifteen dB. This is a re-expression of existing scores,
with no additional simulation or model fitting.
:::

## Dictionary alignment: a controlled diagnostic

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.62\textheight,keepaspectratio]{assets/final_results_grid_shift.pdf}
\end{center}
~~~

**A half-bin shift costs only 0.18 dB at 15 dB SNR in this test.**

~~~{=latex}
{\scriptsize 128 synthetic on-grid channels; four paths/user; reference 12 dB. Observations and solver settings fixed.}
~~~

::: notes
**Main point.** Grid alignment affects this sparse implementation, but
the measured effect is too small to explain most of the high-SNR gap.
The proposed framing must reflect that result.

**Controlled change.** Generate 128 independent channels with four paths
per user on a 128-column spatial-frequency grid. Hold the channels,
pilots, reference, noise observations and starting channel fixed. Change
only the origin of the sparse solver's dictionary by zero, one quarter
or one half of its own bin width. Its penalty and outer/inner budgets
remain frozen within each SNR.

The reference is twelve dB and the two SNRs are zero and fifteen dB.
The sparse policy uses 256 columns at zero dB and 128 columns at fifteen
dB; both use twelve outer updates, eight inner updates and penalty
multiplier 0.3. Therefore a half-bin means half the active solver
dictionary's spacing, not the same physical frequency displacement at
both SNRs. The starting channel is preserved after the shifted dictionary
coefficient initialization.

HS-GS and the learned receiver use no such dictionary, so they are
evaluated on the unchanged observations and appear as horizontal lines.
This is an expected consequence of the controlled intervention; it does
not by itself prove robustness to changed physical channels. Their
online budgets remain their own frozen budgets. No BER or runtime was
measured in this diagnostic.

**Numbers.** At zero dB, Sparse + EM changes from minus 10.3068 to
minus 10.3052 dB under a half-bin shift: a worsening of only 0.0016 dB.
The descriptive paired 95% bootstrap interval is minus 0.0019 to
plus 0.0052 dB. Sparse + EM remains better than the learned receiver
at minus 9.5808 dB and HS-GS at minus 8.8412 dB.

At fifteen dB, Sparse + EM changes from minus 22.5423 to minus 22.3668 dB:
a worsening of 0.1754 dB, with descriptive paired 95% interval
0.1426 to 0.2073 dB. Even with perfect dictionary alignment, the learned
receiver at minus 25.1049 dB and HS-GS at minus 26.0049 dB already
improve over Sparse + EM by about 2.56 and 3.46 dB.
Intervals use 2,000 paired channel-bootstrap draws.

**Interpretation.** Dictionary mismatch is a measurable secondary effect
here, not the demonstrated explanation for most of the performance
difference. Regularization strength, finite solver budgets and other
algorithmic differences remain possible contributors; this test does
not isolate them.

This synthetic, separated, on-grid population differs from the original
continuous-angle benchmark. It is a small mechanism diagnostic at two
SNRs and one reference strength, not proof of universal grid-free
superiority. An oversampled Fourier dictionary spans the channel space;
off-grid channels can be represented by more coefficients, so an
unavoidable quantization error floor should not be claimed.

**Likely question.** Can we say Sparse + EM wins only because the true
angles are on its grid? No. The original comparison uses continuous
angles, and this controlled shift barely changes its low-SNR result.

**Transition.** Having ruled out an overly simple explanation, we next
separate the benefits of learning and the high-SNR recovery mechanism.

**Sources.** November 2 paired dictionary-alignment diagnostic:
frozen setup, retained predictions and observations, summary and
paired-bootstrap results. Exact plotting data are included in the source bundle.
:::
