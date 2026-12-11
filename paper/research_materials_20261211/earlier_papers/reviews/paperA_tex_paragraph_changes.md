# Paragraph-by-paragraph changes to your pasted LaTeX

**Comparison date:** 15 September 2026.

**Your code** means [the pasted LaTeX](/Users/haatim/.codex/attachments/ff588b2c-03f4-400c-ae0f-9f6bd8940094/pasted-text.txt).

**Uploaded version** means [haatim_thesisproj.tex](</Users/haatim/Desktop/haatim_both_papers/paperA_thesisproj/haatim_thesisproj.tex>).

All **P** line numbers below refer to the original pasted text; **U** refers to the uploaded file. Use the quoted paragraph openings after edits change line numbers. Adjacent explanatory paragraphs and their equations are grouped when the recommendation is to replace them together. The companion paragraph index maps every blank-line-separated block in your pasted source to this guide.

## What to take from the uploaded version

Adopt its definition of `\bY`, consistent `y` notation, distinction between Hankel denoising and exact projection, and caution about the second prediction. Its two-stage rank-selection explanation is useful **if it matches the actual estimator**.

Do **not** automatically adopt its assertions that the code refits all pilots, has exactly zero fallback discrepancy, uses a particular path normalization, or uses a fixed ten-path second generator. Those are statements in the uploaded manuscript, not simulation evidence available here. The provided folder contains manuscript and figure files, not the simulation implementation needed to verify them.

Also do not copy its admission that the bounds cannot be reproduced as though that fixes the bounds, its claim that in-sample scoring always chooses the largest rank, or its unrestricted statement that the results apply to any magnitude-only array receiver.

The recommendations below distinguish **safe text corrections**, **conditional method descriptions**, and **missing evidence**. Replacement prose preserves reported numbers without independently validating them.

## 01. Preamble and commands — P3–31; U22–44

**Change now.** Your equation already contains `\bY`, but the command is not defined. The uploaded version adds the missing definition. Add this beside the other matrix commands:

```latex
\newcommand{\bY}{\mathbf{Y}}
```

Keep your other commands and `xcolor`; deleting them is unnecessary. Changing `\rmax` from `r_{\max}` to `r_{\mathrm{max}}` is cosmetic. Keep one style consistently.

The uploaded comments say the equation had no left side. That described an earlier PDF symptom. In **this pasted source**, the immediate issue is the undefined `\bY`, not a missing symbol in the equation text.

## 02. Title, author, and keywords — P34–41, P64–67; U47–56, U79–82

**Keep.** The uploaded title adds manual `\\` line breaks. These are layout changes, not improvements to the argument. Use them only after checking the rendered title. Your author block needs no change from this comparison.

Keep the CCRB keyword only if a properly specified bound remains in the finished paper.

## 03. Abstract — P43–62; U58–77

**Replace.** The uploaded abstract mostly repeats yours and strengthens “falls back” to “falls back exactly.” Neither version fixes the broad claim about all Rydberg receivers or the unvalidated comparative prediction claim.

```latex
\begin{abstract}
We investigate when low-rank Hankel structure improves channel estimation
for a magnitude-only Rydberg atomic receiver with a known reference field.
The proposed Hankel-structured EM-GS estimator exploits the exponential
spatial structure of multipath channels on a uniform linear array and
selects a denoising rank using held-out pilot measurements, including a
full-rank candidate. Paired simulations examine the effects of array
size and channel complexity. Under the tested configurations, the
structural gain decreases as the channel occupies more of the available
Hankel rank, and the estimator can increase aggregate squared error in
some regimes. Normalized effective rank provides a descriptive measure
of these trends across the tested array sizes. Two additional multipath
distributions provide preliminary evidence of transfer within the
geometric ULA model. The results characterize both the benefits and the
limitations of explicit Hankel denoising in this estimation setting.
\end{abstract}
```

Restore a stronger predictive claim only after documenting the predictor and comparing it against path-count alternatives on held-out cases.

## 04. Introduction, paragraph 1: “Sixth-generation...” — P72–80; U86–94

**Edit the last sentence.** The uploaded version leaves the same architecture overgeneralization. Replace the sentence beginning “Unlike a conventional coherent receiver” with:

```latex
In the magnitude-only architecture considered here, the equivalent
readout provides the amplitude of the total RF field rather than its
complex value, so the channel phase must be inferred indirectly.
```

The opening context can remain, though a shorter introduction would leave more room for methods.

## 05. Introduction, paragraph 2: “Recovering a complex channel...” — P82–91; U96–105

**Replace.** The uploaded change from “mainly focus” to “focus mainly” is cosmetic. More useful is precise attribution and a direct distinction from Xu et al.

```latex
Recovering the complex channel from these measurements is a biased
phase-retrieval problem. A known reference field makes the observed
magnitude depend on relative phase; recoverability also depends on the
pilot and reference design. Existing approaches include GS and EM-GS
methods~\cite{gerchberg1972,cui2025}, projected gradient descent for
structured planar-array channels~\cite{xu2025}, and learned unrolled
estimators~\cite{xiao2026}. Here, we study Hankel lifting of a
one-dimensional ULA channel and ask when its low-rank structure improves
estimation under the nonlinear magnitude measurement model.
```

This uses the already checked distinction in the supplied literature. Do not imply that a known reference alone guarantees identifiability.

## 06. Introduction, paragraph 3: “We propose...” — P93–102; U107–116

**Replace.** Both versions make the exact-fallback and predictive statements before specifying the necessary protocol.

```latex
We combine EM-GS with a Cadzow-style Hankel denoising step and select
the structural order using held-out pilot measurements. The candidate
set includes the full Hankel rank, for which the denoising map reduces
to the identity. We examine how the measured gain varies with array
size, path count, and normalized effective rank, and evaluate the
resulting empirical relationship on two additional multipath
distributions. Our emphasis is on characterizing when explicit
structure is beneficial and when its restrictions can increase error.
```

State the final-estimator fallback later, with its conditions.

## 07. System-model heading and figure — P106–120; U118, U142–153

**Keep your `\label{sec:model}`.** The uploaded version drops several useful section labels; do not copy those deletions or replace references with hard-coded section numbers.

Your source includes `fig/ULA.pdf`; the uploaded version instead inputs `fig/fig0_system.tex`. Neither change is scientifically required. If building in the uploaded folder, its TikZ source exists and the following line uses that asset:

```latex
\resizebox{0.86\textwidth}{!}{\input{fig/fig0_system.tex}}
```

If your own project has `fig/ULA.pdf`, you can keep it. The two files need visual comparison before assuming they are interchangeable.

In either caption replace “the photodetector measures the magnitude of the total field” with:

```latex
the optical readout is represented by the equivalent magnitude
measurement $\bZ=|\bG\bS+\bB+\bW|$.
```

Then remove the redundant last sentence if it repeats this point.

## 08. System-model paragraph 1: “We consider an uplink system...” — P122–128; U120–140

**Keep the setup; add a concise scope statement.** Standardize “vapor” or “vapour” throughout. The uploaded version adds an overly long bold paragraph about architecture and an unrestricted applicability claim. Use this instead after your paragraph:

```latex
We consider a calibrated magnitude-only readout and use an equivalent
field-domain observation model. The analysis is specific to this
measurement model and the geometric ULA assumptions below; it does
not describe all Rydberg receiver architectures.
```

If discussing phase-sensitive superheterodyne receivers, add an appropriate modeling reference. Do not say the results apply to any magnitude-only receiver: the array manifold, reference knowledge, and noise assumptions matter.

## 09. Channel introduction, Eq. (channel), and definitions — P130–152; U155–166

**Keep the equation.** The uploaded switch from `\jmath` to `j` is cosmetic; your `\jmath` is consistent and unambiguous.

In the definition paragraph replace its last sentence with:

```latex
Unless otherwise stated, $L_k$ is drawn from
$\mathcal{U}\{3,4,5,6,7\}$, following the path-count setting
in~\cite{xu2025}.
```

Use this only if the path counts really are uniformly drawn. Otherwise describe the actual rule. “Unless otherwise stated” is needed because later experiments use other path counts.

## 10. Spatial-phase explanation and repeated equations — P154–194; U168–197

**Condense the entire group.** The uploaded file retains essentially the same tutorial. Replace the paragraphs starting “The exponential term,” “With half-wavelength spacing,” “The first array element,” and “The factor,” together with their repeated equations, by:

```latex
For a far-field path and half-wavelength element spacing, the spatial
frequency is $\psi_{\ell,k}=\pi\sin\theta_{\ell,k}$. The array
response is therefore a complex exponential across the element index.
The gain $\alpha_{\ell,k}$ accounts for the path amplitude and phase,
and the contributions of all paths add as in~\eqref{eq:chan}.
```

This preserves the physical explanation and removes three equations that repeat Eq. `eq:chan`.

## 11. Channel-vector and matrix definitions — P196–221; U199–206

**Keep.** Both versions have the same mathematical definitions. You may combine them into one display, but no correction is required. Keep column stacking consistent with `\bG\bS`.

## 12. Pilot definition and row/column explanation — P223–234; U208–216

**Keep; add the actual pilot-generation rule when verified.** The uploaded version does not supply it either. The dimensions are correct. Do not infer Gaussian pilots merely from another paper's simulations.

Your statement that both estimators use the same pilot matrix should remain.

## 13. Reference-field definition and explanation — P236–252; U218–231

**Condense both prose paragraphs; keep the dimension of `\bB`.** Suggested replacement around that definition:

```latex
The known reference field is represented by
$\bB\in\mathbb{C}^{N\times P}$. Its coherent superposition with
$\bG\bS$ makes the observed magnitude depend on relative phase.
The reference is assumed known in amplitude and phase throughout
the pilot interval.
```

Still specify how B is generated: a constant-in-time vector, a spatial phase pattern, or another design. Neither version gives this information.

## 14. Field, noise, and observation equations — P254–282; U233–249

**Keep after defining `\bY` in item 01.** You already have the intended left-hand side. For clarity, use the scalar entry `W_{np}` instead of a bold scalar:

```latex
W_{np}\sim\CN(0,\sigma^2).
```

If entries are independent, say so. The marginal distribution alone does not state independence. Keep `\label{eq:obs}`.

## 15. Measurement-problem summary — P284–288; U251–255

**Shorten.** Both files repeat the preceding model. Use:

```latex
Given $\bS$, $\bB$, and the measured $\bZ$, the objective is to
estimate the complex channel matrix $\bG$ from~\eqref{eq:obs}.
```

## 16. Channel assumptions and new normalization — P290–296; U257–283

**Keep the assumptions, but verify the uploaded normalization before adding it.** The uploaded file newly asserts `CN(0,beta_k/L_k)`. That is a valid ensemble normalization but cannot be verified from either TeX file.

If it matches the simulation generator, append:

```latex
The path gains are independent with
\begin{equation}
\alpha_{\ell,k}\sim\CN(0,\beta_k/L_k),
\label{eq:pathnorm}
\end{equation}
where $\beta_k$ is the mean channel power per receive element.
Consequently, $\mathbb{E}|g_k[n]|^2=\beta_k$ independently of $L_k$.
We use equal $\beta_k$ for all users.
```

The last sentence is conditional on equal user powers. Unlike the uploaded prose, say **mean power**, not that each realization has fixed power. If your generator normalizes each realized vector, write that actual operation instead; it is not the same distribution.

## 17. SNR and RSR definitions — P298–300; U285–287

**Keep the single-user convention; make it explicit.** If pilots have unit mean power and item 16 holds, you can write SNR = beta/sigma² and RSR = reference power/beta. Otherwise define the signal-power term actually used.

Neither version resolves ensemble versus realization-specific ratios. Do not mix a single-user ratio here with a total-K-user ratio in borrowed experiment settings.

## 18. Hankel introduction and example — P308–332; U293–310

**Replace the general explanation with an indexed definition.** Both files otherwise leave `p` and the general operator implicit.

```latex
For $\bg\in\mathbb{C}^{N}$, define
\begin{equation}
[\Hank_p(\bg)]_{i,j}=g[i+j-1],\quad
\substack{1\leq i\leq N-p,\\1\leq j\leq p+1}.
\label{eq:hankel}
\end{equation}
Thus samples are repeated along the antidiagonals of an
$(N-p)\times(p+1)$ matrix.
```

You can retain the five-sample matrix as a short illustration, but it is optional once the general definition is given. If using the replacement without the example, remove both the example vector and matrix, not just their prose.

## 19. Rank argument and citations — P334–352; U312–328

**Condense; keep the inequality.** Replace the two paragraphs and their inequality with:

```latex
Each path in~\eqref{eq:chan} contributes a rank-one term to
$\Hank_p(\bg_k)$. Hence
\begin{equation}
\rank\Hank_p(\bg_k)\leq\min\{L_k,N-p,p+1\}.
\end{equation}
This representation exposes the spatial redundancy of the multipath
channel and motivates structured denoising~\cite{cadzow1988,markovsky2008}.
```

No novel theorem is implied by this established property.

## 20. Maximum rank and N = 16 example — P354–378; U330–349

**Keep the capacity equation and your label `eq:cap`.** The uploaded label changes to `eq:rmax`; no rename is needed.

State the actual balanced embedding used. One possible balanced convention is `p=\lfloor(N-1)/2\rfloor`; insert it only if consistent with the implementation, or state the transposed balanced convention actually used.

Replace the final example paragraph with:

```latex
For $N=16$, the balanced Hankel matrix has maximum rank eight.
A channel containing exactly three paths has rank at most three,
whereas forcing a nearly full-rank channel to a much smaller rank
can remove signal components.
```

“Three important paths” does not imply exact rank at most three if additional weak paths exist. This issue remains in the uploaded version.

## 21. Estimator opening, SVD example, and denoising map — P382–429; U353–383, U420–424

**Replace the group with a concise operator definition.** Adopt the uploaded terminology correction, not its long instructional example.

```latex
We apply a Cadzow-style denoising step to each estimated channel
column. Let $\Pi_r$ denote truncated SVD retaining the $r$ largest
singular values. Define
\begin{equation}
\mathcal{P}_r(\bg)=
\Hank_p^{\dagger}\!\left(\Pi_r(\Hank_p(\bg))\right),
\label{eq:cadzow}
\end{equation}
where $\Hank_p^{\dagger}$ reconstructs the channel vector by
averaging entries along each antidiagonal. The selected rank controls
the amount of denoising: a small rank may remove signal components,
whereas the full-rank map leaves the input unchanged.
```

Delete the numerical singular-value example `[10,6,0.3]` and its explanatory paragraph if using this replacement.

## 22. New uploaded discussion of projection and physical structure — insert after item 21; U385–418

**Adopt the distinction, in shorter form.** Add:

```latex
Equation~\eqref{eq:cadzow} is not generally an exact projection onto
the set of rank-$r$ Hankel matrices. Truncated SVD can destroy Hankel
structure, and subsequent antidiagonal averaging can increase rank.
Moreover, low Hankel rank does not enforce the unit-modulus spatial
modes required by~\eqref{eq:chan}; it is a relaxation of the
geometric channel model.
```

Do not copy the uploaded assertion that every low-rank Hankel channel is simply a sum of a few ordinary exponentials without qualification; degenerate/repeated-root cases require more care. The shorter statement avoids that unnecessary converse claim.

The uploaded worked example is useful for internal verification but need not occupy the paper. Its statement “we apply it repeatedly” still fails to specify how many inner sweeps. Distinguish **Cadzow inner sweeps** from **outer EM-GS iterations**. Do not add an unverified sweep count.

## 23. Missing EM-GS update — add before or after item 21; absent from both files

**Required technical addition, not a change supplied by the uploaded version.** Include the baseline update and show where item 21 acts. A conventional matrix form, subject to matching your implementation, is:

```latex
\begin{align}
\bY^{(t)} &= \bG^{(t)}\bS+\bB,\\
\kappa^{(t)} &= 2\bZ\odot|\bY^{(t)}|/\sigma^2,\\
\mathbf{Q}^{(t)} &= \bZ\odot e^{\jmath\arg\bY^{(t)}}
  \odot\frac{I_1(\kappa^{(t)})}{I_0(\kappa^{(t)})},\\
\widetilde{\bG}^{(t+1)} &=
  (\mathbf{Q}^{(t)}-\bB)\bS^{\dagger}.
\end{align}
```

Define elementwise operations, initialization, iteration count, zero handling, and noise-variance knowledge. Then specify the actual structural update. These equations are a baseline template, not a claim that the unseen code implements them exactly. Cite `cui2025`.

## 24. Rank selection, first two paragraphs — P433–449; U428–451

**Adopt the two-stage explanation only if verified.** Replace the paragraphs and candidate-set display with this description if the final estimate is indeed refitted on all pilots:

```latex
We partition the pilot columns into a fitting set $\mathcal{T}$
containing approximately $70\%$ of the pilots and a validation set
$\mathcal{V}$ containing the remainder. For each candidate
$r\in\{1,\ldots,\rmax\}$, an estimate
$\widehat{\bG}^{(r)}_{\mathcal{T}}$ is obtained using only
$\mathcal{T}$ and scored on $\mathcal{V}$. After selecting
$\hat r$, the final channel estimate is recomputed using all $P$
pilots with that rank.
```

Add the actual residual. If it is squared magnitude residual and rank is common across users, the score is:

```latex
\begin{equation}
\hat r=\arg\min_r
\left\|\bZ_{\mathcal{V}}-
\left|\widehat{\bG}^{(r)}_{\mathcal{T}}\bS_{\mathcal{V}}
+\bB_{\mathcal{V}}\right|\right\|_F^2.
\label{eq:rankselect}
\end{equation}
```

Define subscripts as column restrictions. If ranks are selected per user or jointly as a vector, this single-rank score is not a complete description. Verify the loss, split rounding, random split, tie-breaking, and refitting initialization before using this block.

## 25. New uploaded fairness and in-sample-scoring paragraphs — U453–464

**Do not copy either paragraph unchanged.** The uploaded `max|diff|=0` claim needs an actual recorded identity check. A finite check also does not prove that all implementation differences have been excluded.

The claim that in-sample residual “would always prefer the largest rank” holds only in an appropriately nested, globally optimized comparison with the same objective. The practical nonconvex iterative procedure and one-step denoiser do not justify “always.”

Use:

```latex
Validation measurements are separated from fitting measurements to
assess predictive performance when choosing the rank. Reusing only
the fitting residual can favor more flexible candidates. The
full-rank candidate supplies an unconstrained option, but noisy
validation scores can still select a rank that increases channel
estimation error.
```

## 26. Rank-three example and fallback paragraph — P451–465; U466–479

**Delete the example and strengthen the conditions on fallback.** The `\hat r=3` illustration adds little after item 24. Replace the final paragraph with:

```latex
Rank selection does not require the true path count. For
$r=\rmax$, $\Pi_r$ retains all singular values and
$\mathcal{P}_{\rmax}(\bg)=\bg$. Thus the full-rank candidate
reduces to EM-GS when it uses the same pilots, initialization, and
iteration schedule as the baseline.
```

Do not describe noisy rank selection as determining with certainty that a constraint is useful.

## 27. CRLB introduction and complex-number example — P472–506; U485–509

**Condense; neither version supplies the actual bound derivation.** Replace the CRLB introduction and the repeated `3+j4` illustration with:

```latex
Under~\eqref{eq:obs}, each magnitude measurement has a Rician
distribution. We use the associated Fisher information to construct
reference bounds for locally unbiased estimation under the stated
parameterization~\cite{balan2015,cui2025}.
```

Use this only with the derivation described in item 29. Without that derivation, retain the model discussion but do not claim the numerical bounds are established.

## 28. Fisher-information example and following paragraphs — P508–588; U511–552

**Safe minimum edit:** replace each imaginary-part `q` with `y` in the prose at P514 and P523–524. The uploaded file fixes this correctly.

For a research-paper revision, replace the tutorial with the likelihood and full matrix derivation. The simple radial-information example is not the actual channel Fisher matrix. It can remain as intuition in thesis background material.

The paragraph “In practice, we use several pilot measurements” should not imply that every additional pilot necessarily provides a new independent information direction. The final paragraph about exploiting a larger array belongs in the structural discussion; remove this duplicate if already covered there.

## 29. CCRB subsection — P590–627; U554–593

**Do not adopt the uploaded “not enough to reproduce these curves” paragraph as the solution.** It explicitly acknowledges a submission blocker but leaves the unsupported curves in place.

Choose one evidence-dependent route:

1. Retain bounds and provide the real parameter vector, Rician likelihood, derivatives, tangent-space basis U, rank assumptions, trace normalization, and averaging. State whether angles and path counts are known and how geometric and fixed-rank Hankel models differ.
2. Remove the bound curves and numerical gap claims until they can be reproduced. Revise Fig. 2(a), its caption, the keywords, results subsection, and conclusion consistently.

There is no honest ready-to-paste paragraph that can replace the missing computation. Preserve the existing warning that biased estimators need not obey an unbiased-estimator bound, but do not use it to justify unverifiable curves.

## 30. Experimental setup, first paragraph — P635–638; U600–603

**Keep the default values.** Both files state N = 32, K = 3, RSR = 12 dB. No substantive difference needs importing. Define exceptions through the table and individual experiments.

## 31. Monte Carlo paragraph — P640–647; U605–612

**Replace and reconcile counts.** Neither file resolves the 300–400 statement versus 276/266 in the transfer tests. Use:

```latex
All estimator comparisons use paired channel, pilot, reference-field,
and noise realizations. The trial count is specified for each
experiment. Both estimators receive the same measurements, and the
full-rank configuration is compared with the EM-GS baseline using
matched initialization and iteration settings.
```

Then actually provide the counts. Do not merely remove the numerical information. Any trial exclusions must be stated with their reason.

## 32. Main statistic and SNR sampling — P649–654; U614–619

**Replace the informal metric description with definitions.** Neither uploaded metric definition distinguishes all aggregations. A useful definition is:

```latex
For trial $i$ and method $m$, define
$e_{m,i}=\|\widehat{\bG}_{m,i}-\bG_i\|_F^2$ and
$\eta_{m,i}=e_{m,i}/\|\bG_i\|_F^2$.
The paired per-trial gain is
$d_i=10\log_{10}(e_{\mathrm{EM-GS},i}/e_{\mathrm{HS-GS},i})$.
We report its median separately from the aggregate gain
$10\log_{10}(\sum_i e_{\mathrm{EM-GS},i}/
\sum_i e_{\mathrm{HS-GS},i})$.
```

Use the last expression only if the implementation aggregates raw squared errors. If it aggregates `eta`, write that. Define the plotted NMSE separately, identify how operating-point summaries are combined, and state how intervals are obtained. Keep the SNR sampling description if verified.

## 33. Configuration table — P656–676; U621–635

**Keep your compact table formatting.** The uploaded larger formatting is not a scientific correction. Keep your `\mathcal{U}[-10,20]` notation rather than importing `\mathcal{U}(-10,20]`.

Neither version defines T, “Order search,” TB, or TD. Add their actual meanings; do not guess that “Order search = 25” is a rank when the maximum rank at N = 32 is 16. It might be an iteration count, but the files do not establish that.

If the six fixed SNRs are −5, 0, 5, 10, 15, 20, write them explicitly in place of the ambiguous `\{-5,\ldots,20\}`.

## 34. Main performance paragraph and bound-gap paragraphs — P681–701; U639–656

**Keep the reported empirical gain, with precise wording.** Replace “The Hankel projection is active” with “A rank below `\rmax` is selected” if that is the actual definition of active.

Retain 2.46–3.05 dB and the 2.68 dB average only with a declared statistic. The uploaded version leaves all unsupported bound-gap interpretations intact. Apply item 29 to the 0.143 dB, 7.05–7.11 dB, and 4.39–4.93 dB claims: verify them with reproducible bounds or remove them and the curves.

## 35. Gain equation and main figure — P703–725; U658–674

**Fix the gain units; retain your labels.** If keeping the generic NMSE subtraction, write:

```latex
\begin{equation}
\dhs=\mathrm{NMSE}_{\mathrm{EM-GS,dB}}
-\mathrm{NMSE}_{\mathrm{HS-GS,dB}},
\end{equation}
```

Explain that this is a difference of consistently aggregated dB NMSE values, not automatically the median of paired trial gains from item 32.

The uploaded figure filename is `fig/fig1_twopanel.pdf`; yours is `fig/fig1_twopanel_compact.pdf`. Change the path only according to which asset you actually distribute. Keep `fig:main`. Check line-style explanations and the bound curves before final rendering.

## 36. Array-size setup and summary table — P730–746; U678–698

**Keep the values; specify aggregation and units.** Explain whether twelve operating points are averaged after computing their medians, or whether all trials are pooled first. Those procedures differ. Add dB to the three numerical column headings.

No substantive change in the uploaded version resolves this.

## 37. Array-size interpretation, capacity recap, N = 8/N = 32 paragraphs — P748–774; U700–722

**Condense the repeated capacity examples.** Keep the observation that reported median gain rises from 0.225 to 3.226 dB. Replace the repeated capacity formula/table and two explanatory paragraphs with:

```latex
For the balanced embedding, $\rmax$ increases from four at $N=8$
to sixteen at $N=32$. With comparable path complexity, the larger
array therefore offers more redundancy that a low-rank denoiser can
exploit. This interpretation is consistent with the observed gain
trend, rather than a guarantee for every channel realization.
```

## 38. Baseline invariance — P776–781; U724–729

**Keep, with a small qualification.** Start “In this experiment, EM-GS NMSE changes by less than 0.2 dB...” rather than suggesting a universal result. Both versions otherwise give a reasonable explanation: row-wise estimation adds unknowns as well as observations.

## 39. Median versus aggregate error and inactive trials — P783–795; U731–749

**Adopt the uploaded caution, but remove an unsupported causal explanation.** Replace both pasted paragraphs with:

```latex
At $N=8$, the paired median gain is $0.225$~dB, whereas the
aggregate squared-error gain is $-0.254$~dB. Thus the typical
paired trial improves while the total squared error increases under
the reported aggregation. The full-rank option is selected in
$41.8\%$ of trials, contributing a mass of zero gains when the
fallback matches EM-GS. The two statistics describe different aspects
of the error distribution; including an unconstrained candidate does
not guarantee that rank selection avoids harmful choices.
```

The 41.8% mass does not by itself pin the median to zero or establish which failures dominate total error. Retain a more detailed failure explanation only if supported by trial-level analysis.

## 40. Path-count setup — P800–803; U754–758

**Adopt a normalization sentence only after item 16 is verified.** Append:

```latex
The normalization in~\eqref{eq:pathnorm} keeps the mean received
channel power per element fixed as $L$ changes.
```

Do not import “only the complexity changes” as a claim that every other distributional property is fixed.

## 41. Path-count findings and explanation — P805–839; U760–783

**Keep numbers; soften the small negative endpoint.** Replace “which means that the Hankel constraint no longer helps” with:

```latex
giving a slightly negative point estimate at this operating point.
```

Add uncertainty before claiming reliable harm at −0.12 dB. Keep the rank interpretation but remove the repeated `ceil(32/2)=16` equation. The 0.191 dB baseline variation supports the observed trend, not proof of its unique cause. The transition to effective rank can stay.

## 42. Effective-rank motivation, example spectra, and definition — P844–889; U787–817

**Condense the introductory examples and keep the definition.** The uploaded changes here are mostly formatting. Suggested replacement for the first motivation paragraphs and two spectrum displays:

```latex
Path count does not distinguish channels whose components have
different relative strengths or angular separations. We therefore
characterize the singular-value distribution of the noiseless Hankel
matrix using the effective rank of~\cite{royvetterli2007}.
```

Keep the entropy formula; add `0\ln0=0`. Say whose Hankel matrix is used and how K user-specific values are aggregated. Neither file currently gives that rule. Do not substitute squared singular values without changing the definition and reported analysis.

## 43. Normalization and fraction examples — P891–932; U819–843

**Keep `rho = reff/rmax`; delete the repeated arithmetic displays.** Replace their prose with:

```latex
The normalized effective rank $\rho=\reff/\rmax$ measures
effective spectral occupancy relative to the embedding's maximum
rank. For example, $\reff=4$ and $\rmax=16$ give $\rho=0.25$.
It is a descriptive channel statistic, not by itself a guarantee of
denoising benefit.
```

Use “maximum Hankel rank” rather than communication capacity.

## 44. Boundary paragraph and figure — P934–951, P969–976; U845–862

**Keep reported locations only with their estimation procedure.** Neither file explains how 0.588, 0.518, and 0.544 were extracted. Add the actual interpolation/fitting rule and uncertainty; do not invent it.

Replace the final interpretation with:

```latex
These values occupy a similar range across the tested array sizes.
This suggests that normalized effective rank helps organize the
observed gain trends, but does not establish a universal threshold.
```

Your figure uses `fig:boundary` and `fig/fig2_boundary_clean.pdf`; the uploaded file uses `fig:rho` and `fig/fig7_boundary_invariance.pdf`. Keep your label, changing only the asset path if needed. Do not copy a `\ref{fig:rho}` without its matching label.

## 45. Forced-active test and oracle-statistic limitation — P953–967; U864–876

**Edit the test paragraph; keep the limitation.** Use “Cadzow denoising” instead of “projection,” call −0.075 dB a negative point estimate, and replace “helps prevent this problem” with:

```latex
The adaptive method includes an unconstrained candidate, although
finite validation data can still lead to harmful rank choices.
```

Keep the statement that rho is computed from the true noiseless channel. Add that noise level and pilot configuration can affect the gain even at the same rho. The uploaded file does not resolve this limitation.

## 46. Transfer-test opening and fixed predictor — P981–989; U880–888

**Condense, then add the missing predictor details.** Replace the two introductory paragraphs with:

```latex
We next evaluate the previously fitted relationship on two additional
multipath distributions without refitting it to their results.
```

That sentence remains conditional on the experimental protocol. Follow it with the actual function, fitting data, fitting procedure, and trial/user aggregation. Both files merely refer to a “previously obtained relationship”; neither specifies it.

## 47. First transfer case — P991–1011; U890–906

**Keep the numbers; replace “only 0.13” with “approximately 0.13.”** Combine the rho and predicted-gain displays into prose to save space.

Provide the clustered generator's cluster counts, ray counts, angle distribution/spread, gain profile, and normalization. Both versions omit them. Clarify what the 276 trials represent and which statistic has the confidence interval.

## 48. Second transfer case — P1013–1021; U908–924

**Conditional addition: name the second generator, but verify it first.** The uploaded file asserts ten paths, independent uniform angles, and `CN(0,1)` gains. The supplied precoding reference does contain a ten-path simulation, but citing it does not prove that your 266 trials used that implementation.

There is also a consistency issue: raw `CN(0,1)` gains conflict with an unconditional claim that all gains use `CN(0,beta/L)` at fixed beta unless a subsequent normalization is specified.

If the case really uses ten paths and normalized gains, a suitable paragraph is:

```latex
The second test uses ten paths per user with independently sampled
angles on $(-\pi/2,\pi/2)$ and the gain normalization
in~\eqref{eq:pathnorm}. This is a ten-path ULA test inspired by
the multipath setting of~\cite{precoding2408}, rather than a
reproduction of that paper's complete transceiver configuration.
The reported normalized effective rank is $\rho=0.400$.
```

Use this only after verifying those details. If raw gains plus a later scaling are used, describe both operations. The reference also has its own array spacing and transmit-side model; do not imply exact replication.

Keep the 0.648/0.963 dB values and interval as reported, with the metric defined.

## 49. Transfer summary table and interpretation — P1023–1047; U926–957

**Keep the table; replace all interpretation paragraphs with one consistent paragraph.** The uploaded file correctly adds a caution, but then retains “reasonably close predictions” immediately afterward and strengthens “suggest” to “show.” Do not copy that contradiction.

```latex
The first prediction lies within the reported confidence interval of
the measured gain, whereas the second does not. These intervals
quantify uncertainty in the measured statistic, not predictive
uncertainty, so this comparison is not a formal test of the fitted
relationship. The two cases provide preliminary transfer evidence
within the geometric ULA family; they do not establish accurate
prediction across arbitrary channel distributions.
```

Do not claim “the correct part of the curve” unless a criterion for that assessment is defined.

## 50. User-count and runtime paragraphs — P1052–1066; U961–974

**Keep, with missing definitions added.** The uploaded file changes almost no substance here. Explain whether 0.094 dB is a range across K, a maximum difference across SNR, or another statistic. Give uncertainty before describing invariance.

For runtime, add absolute times, hardware, stopping rules, and the comparison with EM-GS. Percentages alone do not establish computational efficiency. If those results are unavailable, retain the percentages as a narrowly described cost breakdown.

## 51. Repeated versus one-shot denoising — P1068–1079; U976–987

**Adopt the uploaded equivalence caveat; verify its “cheaper” assertion.** Replace the result paragraph with:

```latex
The two variants differ by $0.003$~dB in mean gain over the tested
cases. This suggests that a final denoising stage may capture much of
the benefit in this setting. A small mean difference does not establish
equivalence at every operating point or in the tails of the error
distribution. Runtime and paired performance differences are therefore
reported separately.
```

The last sentence requires actually reporting those comparisons; omit it until that is done. Define whether “one shot” means one outer application with multiple inner Cadzow sweeps or one individual SVD/averaging step. Both files currently leave that ambiguous.

## 52. Conclusion's first six paragraphs — P1083–1123; U991–1025

**Replace the repeated explanation, formula, and examples with two short paragraphs.** Neither version needs to re-teach effective rank in the conclusion.

```latex
We studied the benefits and limitations of Hankel denoising for
magnitude-only Rydberg channel estimation. In the reported simulations,
the gain increases with array size and decreases as multipath
complexity grows. At $N=32$, the reported gain changes from
$7.04$~dB for $L=2$ to $-0.12$~dB for $L=16$, illustrating that
explicit structure is not uniformly beneficial.

Normalized effective rank organizes the observed trends across the
tested array sizes, and two additional channel distributions provide
preliminary evidence of transfer within the geometric ULA model.
The results also motivate examining a simple final denoising stage,
whose mean gain is close to that of repeated application in the
tested cases.
```

These statements remain descriptions of your reported simulations, not a new verification of the numbers.

## 53. Limitations paragraphs — P1125–1144; U1027–1055

**Keep the simulation-only and true-channel limitations; add scope and operator limitations concisely.** Replace the limitations group with:

```latex
\textbf{Limitations.} The study uses simulated channels under the
geometric ULA and equivalent magnitude-noise models; no measured
hardware data are evaluated. The effective rank is computed from
the true noiseless channel and is used for analysis rather than as
an available receiver statistic. The Cadzow operation relaxes the
physical channel model and is not generally an exact projection onto
a fixed-rank Hankel set. The observed gain trends and near-zero-gain
locations should not be interpreted as universal performance laws.
```

If bounds remain after item 29 is resolved, append:

```latex
The CRLB and CCRB are conditional reference bounds under their stated
regularity and local unbiasedness assumptions; the evaluated
estimators are not assumed to satisfy those conditions.
```

Do not append the uploaded sentence admitting that the numerical curves cannot be reproduced. Resolve the deficiency or remove the curves.

## 54. Bibliography — P1147–1242; U1057–1128

**Keep existing keys unless you deliberately update every citation.** The uploaded version renames `haldar2014loraks` and `tang2013offgrid` without a substantive change. That is unnecessary.

It adds:

```latex
\bibitem{precoding2408}
M.~Cui, Q.~Zeng, and K.~Huang, ``MIMO precoding for Rydberg atomic
receivers,'' arXiv:2408.14366, 2024.
```

The title, authors, and identifier match the supplied reference. Add this entry if using item 48, while still verifying your own simulation generator separately.

A static check found that both sources list four uncited works: Chen/Chi, Jin/Lee/Ye, Haldar, and Tang et al. Either use them meaningfully in the related-work discussion or remove them. Do not change citation keys merely to match the uploaded file.

Keep author/review comments out of manuscript prose. Comments such as “confirmed by the author” or “the implementation refits” in the uploaded file are not independent evidence of the underlying experiment.

## Source-level checks and boundaries of this comparison

- Your pasted source uses `\bY` without defining it; the uploaded file defines it.
- Both files' explicit `\ref`/`\eqref` and bibliography keys resolve internally in a static scan.
- Your section labels are more useful than the uploaded hard-coded section references; preserve them.
- Figure filenames differ. In the uploaded folder, the available assets are `fig0_system.tex`, `fig1_twopanel.pdf`, and `fig7_boundary_invariance.pdf`. Your differently named assets may exist in your own project, but are not present in that folder.
- Source wrapping, optional math spacing, italic `j` versus `\jmath`, and author-block layout are not substantive changes.
- This was a source comparison, not a compilation or simulation run. No source manuscript was overwritten.

## Recommended editing order

1. Apply the safe fixes: define `\bY`, fix q/y, preserve labels, and resolve asset paths.
2. Replace the abstract, scope, related work, and denoising terminology with the shorter formulations above.
3. Verify the normalization, refitting, rank rule, and sweep counts against code before adding those claims.
4. Resolve the bound derivation or remove its dependent figures and claims.
5. Define the statistics, predictor, and generators; then revise the results and conclusion to match the evidence.
6. Compile the actual final project and inspect equations, figure references, line styles, and table width.

**The uploaded file is a partial revision, not a submission-ready authority. Use its sound corrections selectively and do not replace missing experimental evidence with stronger prose.**
