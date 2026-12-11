## Backup: comparison budgets and the GDAP adaptation

| Method | Online computation in the focused comparison |
|:---|:---|
| EM-GS | Spectral start; 100 EM updates |
| HS-GS, GDAP, Fast GDAP | 16 ranks $\times$ 25 search updates; 100 final updates |
| Learned receiver | Frozen ten-stage adaptive model in this SNR range |
| Sparse + EM | Frozen condition-specific dictionary and solver budgets |

The three rank-based methods use the same **21/9 split**, Rician selection and one Hankel sweep.

Equal observations and information do not imply equal runtime.

::: notes
**Main point.** Distinguish shared information, matched control budgets
and actual computation.

All methods receive the same magnitudes Z, pilots S, reference B and
variance v. The classical rank-based methods share a first-21/last-nine
pilot split. Each selects its own rank from one through sixteen using
held-out Rician likelihood, with 25 updates per candidate. It then
restarts spectrally and refits on all thirty pilots for 100 updates.
The search is part of its online cost. Rank sixteen permits filtering
to be skipped. The highlighted HS-GS comparison uses one filtering
sweep, while the earlier paper also studied a four-sweep version.

GDAP is adapted to the affine multiuser measurement map: the reference
stays inside the magnitude, and each user's channel is Hankel-filtered.
The measurement step is an amplitude-gradient update with backtracking.
Fast GDAP also projects through a tangent space built from the previous
low-rank factors. These adapted methods are not a verbatim reproduction
of the original ISIT measurement system.

Fast GDAP's name does not guarantee lower complete runtime here.
For these small Hankel matrices, tangent operations and the common rank
search can offset a cheaper truncation step. Similar error curves do
not imply identical algorithms; their high-SNR results can differ.

The learned model amortizes its adaptation through offline training.
Sparse EM retains a frozen lookup of dictionary size, penalty multiplier
and inner/outer iterations. Neither is claimed to use the rank-search
budget of the classical controls. Its dictionary has 128 or 256 columns;
the diagnostic at zero and fifteen dB uses twelve outer and eight inner
steps, but that is not a universal setting for the full sparse policy.

**Likely question.** Is this an equal-time comparison?
The accuracy figures share observations and explicit algorithm settings.
The accompanying measured runtime supplies the cost comparison.
They are not constructed by forcing every estimator to exactly the
same elapsed time.

**Sources.** Frozen November 2 comparison and negative-SNR extension
protocols; focused learned-receiver figure documentation; grid diagnostic
setup; Zhang, Chen and Wei, ISIT 2025.
:::

## Backup: what the sparse dictionary assumes

$$
G=A_DX,\qquad
\min_X\frac12\|A_DXS-(Q-B)\|_F^2+\lambda\|X\|_1.
$$

- Same observations, Rician update, reference and variance.
- Fixed spatial-frequency dictionary; a preference for few coefficients.
- No true angles, support, path count or channel norm supplied.

For this oversampled Fourier frame,
$$
A_DA_D^H=(D/N)I.
$$
Off-grid channels remain representable, potentially with more coefficients.

::: notes
**Main point.** The sparse method has a different regularization
preference, not privileged access to the true channel.

The dictionary provides a finite set of candidate spatial patterns.
The coefficient matrix X weights those patterns for each user. A complex
ell-one penalty favors representations using relatively few large
coefficients. It can suppress noise strongly, which helps explain why
it is competitive in noisy operation. This is a mechanism consistent
with the results, not a complete causal attribution of every gap.

The dictionary columns are unit-norm Fourier steering vectors. Because
the frame spans the N-dimensional channel space, any channel vector can
be represented. Off-grid paths can require a less sparse coefficient
pattern, so regularization can introduce approximation bias even without
an absolute representation barrier.

The controlled diagnostic changes only the dictionary origin while
keeping the observations, penalty and solver budgets fixed at each SNR.
It starts from a specially constructed on-grid channel population,
not the continuous-angle population used in the main benchmark.
The half-bin loss at fifteen dB is 0.1754 dB with a descriptive paired
interval [0.1426, 0.2073] dB. At zero dB the change is 0.0016 dB,
interval [-0.0019, 0.0052] dB.

These shifts do not explain most of the fifteen-dB gap to HS-GS or the
learned receiver, because both already outperform perfectly aligned
sparse estimation there. Conversely, sparse estimation remains better
at zero dB in this diagnostic. A claim that grid mismatch alone causes
the observed crossover would be unsupported.

**Likely question.** Can Sparse EM be dismissed for making more assumptions?
It uses a different prior with useful and limiting effects. HS-GS also
relies on structured propagation and array geometry. The scientifically
useful comparison is which prior and computation budget work in each
tested regime.

**Sources.** Adapted sparse-EM implementation and frozen policy; paired
dictionary-alignment diagnostic of November 2.
:::

## Backup: the algebraic starting estimate

For a repeated nonzero reference $b_n$, set
$$
c_n=g_n/b_n,\qquad y_{np}=\frac{Z_{np}^2-v}{|b_n|^2}-1.
$$
Then
$$
\mathbb E[y_{np}\mid G,S,B]
=2\operatorname{Re}(c_n^Ts_p)+|c_n^Ts_p|^2.
$$

- Fit the linear and quadratic coefficients as a real linear regression.
- For $K=3$: **6 channel coordinates + 9 nuisance coordinates**.
- Require rank 15, condition number $\le10^8$, and finite coefficients.

The resulting channel is a new start for EM refinement.

::: notes
**Main point.** Squared magnitudes yield a linear problem in an enlarged
set of coefficients, which supplies a different initialization.

**Derivation.** The conditional mean of a noisy intensity is
$\mathbb E Z_{np}^2=|g_n^Ts_p+b_n|^2+v$.
Subtract v, divide by the squared reference magnitude and subtract one.
Writing $c_n=g_n/b_n$ gives the displayed identity.

Expand the square. The resulting real design contains columns
$2\operatorname{Re}s_i$, $-2\operatorname{Im}s_i$, $|s_i|^2$,
$2\operatorname{Re}(s_i s_j^*)$ and
$-2\operatorname{Im}(s_i s_j^*)$ for each pair i<j.
For three users, there are six linear coordinates, three diagonal
quadratic coordinates and six cross-term coordinates: fifteen in total.
The least-squares regression treats the quadratic terms as nuisance
variables rather than enforcing consistency with a rank-one product.
The linear coordinates recover c, then multiplication by b gives g.

This initialization requires the design to have full column rank.
The implementation uses an SVD-based solve, checks its conditioning,
and rejects nonfinite results or a reference that is not repeated.
Constant-modulus fitting pilots make several design columns identical;
the current fifteen-column implementation then fails its rank check.
The Gaussian fitting pilots are distinct from the QPSK data symbols.

With correct calibration and full rank, the unselected linear estimator
is conditionally unbiased, and at zero noise it is exact in exact
arithmetic. Those statements do not transfer automatically to a later
filtered, refined and selected receiver. Ordinary least squares is also
not asserted to be minimum variance.

The recovery branch runs twenty Rician EM updates from this new start,
then applies the inherited final-filter rule and fitting-likelihood
acceptance. It replaces the whole channel estimate only when accepted.

**Sources.** Current reliability supplement, Intensity Regression:
Coefficients, Noise and Scope; implemented algebraic-start checks.
:::

## Backup: full-range channel-error comparison

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.70\textheight,keepaspectratio]{assets/final_results_fullrange.pdf}
\end{center}
~~~

Across 153 settings: HS-GS **$-39.828$ dB**; complete receiver **$-38.620$ dB**.

::: notes
**Main point.** The full operating range makes the accuracy/computation
trade-off visible and avoids extrapolating from the focused noisy window.

**How to read.** Each panel fixes reference strength. The horizontal
axis is SNR from zero to sixty dB. Each point averages three path-regime
dB scores. Learned-family scores also average three frozen model fits;
there is no ensemble of channel predictions. Lower NMSE is better.
Straight segments connect measured settings, including the denser
transition measurements between twenty and forty-five dB.

These are the 153 original reference/path/SNR conditions of the
November 2 matched comparison, replaying the final test bank. The
negative-SNR extension belongs to the focused comparison and is not
included in this full-grid mean.

HS-GS with one sweep gives mean-setting NMSE -39.828 dB, versus
-38.620 dB for the complete receiver. Therefore the learned receiver
cannot be presented as the most accurate method on this metric.
Its newer slower-window full-pipeline p90 is about 4.46 ms versus
127.03 ms for HS-GS, including the latter's rank search. This is an
implementation- and host-specific trade-off.

The complete receiver also improves substantially over its adaptive
core in selected high-SNR regions, which motivated the fixed schedule
and recovery design. That does not prove learning is needed at high
SNR: the separately tested algebraic start is a strong classical option.

**Likely question.** Why keep the shorter plot in the main talk?
It resolves the noisy region requested for the presentation and shows
where the adaptive core operates. This full-range backup supplies the
remaining regimes and makes their different behavior explicit.

**Sources.** November 2 audited full comparison summary and complete
timing table; plotted values retained with this presentation.
:::

## Backup: which study answers which question

| Study | Scope | Independent physical channels |
|:---|:---|:---|
| Earlier controller ablation | 126 settings; 21-input training | 4,032 |
| Final recovery test | 153 settings; 0--60 dB | 1,152 |
| Focused six-method comparison | 54 settings; $-10$--15 dB | 1,152 |
| Dictionary-alignment diagnostic | 0/15 dB; reference 12 dB | 128 |

Channels are reused across SNR. Three trained fits are scored separately.

Scores from different studies are not one common leaderboard.

::: notes
**Main point.** Different experiments answer different questions.
Sample counts and training contexts must remain attached to their results.

The earlier controller study compares matched fixed, adaptive and
recurrent alternatives and classical controls. The models were trained
with twenty-one input pilots and tested with thirty. Its 126 settings
and 4,032 main channel draws support that component comparison.
They are not the final receiver's deployment study.

The final recovery experiment uses thirty-pilot inputs and a new
wrapper selected before fresh testing. It has 153 settings and
19,584 coupled SNR cases, but only 1,152 independent channel/pilot/noise
anchors. The same standardized noise and physical channel are reused
at different noise scales.

The November 2 comparison replays that final bank for new GDAP controls
and adds a separately frozen negative-SNR extension. The displayed
minus-ten-to-fifteen-dB window contains six SNRs, three references and
three path regimes: 54 settings and 6,912 coupled cases on 1,152
independent anchors. It is an additional paired comparison, not a new
independent confirmation of the complete receiver.

The dictionary diagnostic uses 128 new channels with four paths per
user and reference strength twelve dB. The channel frequencies begin
on a 128-column grid. Only the estimator's dictionary origin changes;
the data do not. Results at zero and fifteen dB are conditional on
this designed population.

Three learned fits vary training seeds on the same data population.
They represent training variability, not three independent channel
populations. The displayed curves average their scores. Resampling
must preserve pairing across methods and reused SNR cases; treating
every case or fit as an independent channel would overstate evidence.

**Sources.** Earlier compact-controller protocol; current final-test
protocol; focused comparison documentation; grid-diagnostic setup.
:::
