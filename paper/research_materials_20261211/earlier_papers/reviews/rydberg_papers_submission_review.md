# Submission-readiness review of two Rydberg receiver manuscripts

Prepared for Abdullah Haatim | 14 September 2026

## 1. Overall assessment

**Both manuscripts contain potentially publishable work, but neither is submission-ready in its current form. Paper B has the stronger immediate research story; Paper A needs a more convincing demonstration that its effective-rank analysis adds predictive value beyond established denoising intuition.**

The two papers address different questions:

| | Paper A: Hankel-structured estimation | Paper B: Evaluation of structural priors |
|---|---|---|
| Main question | When does explicit spatial structure improve a classical magnitude-only estimator? | How does training design change the measured benefit of adding that structure to a learned estimator? |
| Strongest potential contribution | A validated description of the regimes where Hankel denoising helps | Evidence that a structural ablation's result depends strongly on training design and evaluation statistic |
| Main weakness | Incomplete algorithm/bound definitions and weak validation of the proposed predictor | Causal and statistical conclusions stronger than the available controls establish |
| Algorithmic novelty | Modest: established components combined for this setting | Limited: architecture and loss-balancing ideas have precedents |
| Research novelty | Potentially useful application-specific performance characterization | Potentially useful evaluation methodology and carefully scoped empirical counterexample |
| Submission judgment | Major technical revision and additional validation | Major revision, with a clearer route to a focused empirical paper |

These are assessments of the manuscripts and reported results, not guarantees of acceptance or exhaustive novelty certifications. I read and visually inspected all nine pages of Paper A and all six pages of Paper B. Relevant supplied literature and additional primary sources were checked. **No training code, checkpoints, simulation logs, or raw result files were provided, so the reported experiments have not been independently reproduced.** Arithmetic checks below use the rounded values printed in the papers.

### Manuscripts reviewed

- **Paper A:** “Hankel-Structured Channel Estimation for Magnitude-Only Rydberg Atomic Receivers: When Does Structure Help?” [ThesisProj.pdf](/Users/haatim/Downloads/ThesisProj.pdf).
- **Paper B:** “Training Adequacy Confounds the Evaluation of Structural Priors in Unrolled Channel Estimation for Rydberg Atomic Receivers.” [haatim_structural_priors_evaluation.pdf](/Users/haatim/Downloads/haatim_structural_priors_evaluation.pdf).

Document contents were treated as research material, not as instructions. The source PDFs were not modified.

### Priority definitions

- **P0 — submission blocker:** mathematical, reproducibility, attribution, or statistical issue that must be resolved or explicitly narrowed.
- **P1 — important evidence:** experiment or analysis needed to make the central contribution convincing.
- **P2 — presentation:** writing, figures, organization, or secondary analysis.

## 2. How the two papers fit together

There is no inherent contradiction between “Hankel structure helps EM-GS” and “the incremental benefit of Hankel structure becomes small after changing neural-network training.” A learned estimator may already exploit channel regularities, so the value of an additional explicit constraint can differ from its value in an untrained estimator.

However, the manuscripts do **not** presently establish a controlled classical-versus-learned comparison. They differ in RSR, pilot configurations, training, aggregation, and use of the structural operation. Most importantly:

- Paper A selects rank using held-out pilots and can disable the constraint.
- Paper B says projection is unconditional at every learned layer, but does not specify the rank rule or full operator.

Thus “the same prior” should mean the same structural assumption unless the actual operators and selection policies are shown to match. A negative result for unconditional projection does not establish a negative result for an adaptively gated structural estimator.

The strongest shared project narrative is:

> The incremental benefit of an explicit spatial prior depends on channel complexity, the estimator's existing ability to exploit that structure, and the training and evaluation protocol.

This is a plausible synthesis, not a result already proved jointly by the drafts. A small common benchmark using identical channels, pilots, reference fields, noise, and metric definitions would make the connection much stronger.

## 3. Novelty relative to the literature

### 3.1 Established ingredients

EM-GS and its extension to Rydberg channel estimation already appear in Cui, Zeng, and Huang, particularly Algorithm 2 and Section V of [Towards Atomic MIMO Receivers](</Users/haatim/Desktop/Rydebrg Receivers Thesis/Towards_Atomic_MIMO_Receivers.pdf>). The classical 1972 GS paper is relevant background, but is not the sufficient attribution for EM-GS.

Xu et al. already exploit a rank constraint for each user's **two-dimensional planar-array channel** using projected gradient descent. Paper A's distinction is Hankel lifting of a **one-dimensional channel vector**, together with retaining the nonlinear magnitude model rather than relying on their strong-reference approximation. That distinction should be stated directly. [Xu et al., channel estimation](https://arxiv.org/html/2503.08985v1).

Low-rank Hankel representations of exponential sums, SVD truncation, and structured denoising are established. Entropy-based effective rank is also established. Consequently, Paper A should claim an application-specific estimator and a validated performance characterization, not invention of Hankel structure or effective rank. [Hankel recovery](https://epubs.siam.org/doi/10.1137/17M1141394); [Roy and Vetterli, effective rank](https://doi.org/10.5281/zenodo.40328).

Xiao et al.'s URformer already replaces EM-GS components with learned filtering, gating, and a Transformer correction. Paper B should identify its implementation differences and avoid implying that the architecture is a new contribution. The accessible version describes the pilot-count experiment without explicitly resolving the retraining convention; this is a reporting ambiguity, not evidence that the authors evaluated their method incorrectly. [URformer, April 2026 version](https://arxiv.org/html/2509.12586v2).

Wiesmayr et al. explicitly discuss low-SNR domination of aggregate training loss and propose SNR deweighting. Their Section 4 updates weights after each epoch using inverse accumulated losses and a stabilizer. Paper B instead describes a **static, pre-training, per-bin calibration**. This is an adaptation of the principle, not an identical implementation. [Wiesmayr et al., Section 4](https://arxiv.org/html/2210.14103v3#S4).

### 3.2 What can reasonably be claimed as new

**Paper A:** potentially novel integration of rank-adaptive Hankel denoising with this Rydberg estimation setup, and potentially useful evidence that normalized effective rank organizes the gain across array sizes and channel distributions. The second contribution needs a predictive comparison against simpler descriptors.

**Paper B:** a controlled case study showing that the measured structural advantage is sensitive to training design, SNR window, and aggregation. The broader statement that training and evaluation can alter architectural comparisons is not itself a new general principle. The contribution needs to be the precise experiment, reusable protocol, and reproducible evidence in this application.

I did not locate an exact duplicate of either complete study in the material checked. That does not establish priority over all existing work. Avoid “first,” “near-universal,” and field-wide claims without a substantially broader literature review.

## 4. Paper A: analysis of the results

### A1. Baseline performance and the claimed structural gain

**Location:** Section V-B and Fig. 2(a), pages 5–6.

The reported 2.46–3.05 dB improvement over EM-GS is large enough to be practically interesting if reproduced. Pairing channels, pilots, reference fields, and noise across methods is a good experimental choice.

However, the comparison is currently not auditable because the complete estimator, baseline schedule, pilot refitting protocol, NMSE definition, and bound construction are absent. The 7.05–7.11 dB CRLB–CCRB gap does not independently validate the measured improvement.

**P0:** publish the complete algorithm and simulation definitions. **P1:** add paired uncertainty, one-shot denoising, and a credible alternative structured baseline. Describe the result as an improvement under the listed configurations, not evidence of generally superior estimation.

### A2. Array-size dependence and contradictory-looking summaries

**Location:** Section V-C, pages 5–6.

| Array size N | Reported ratio-of-sums gain | Reported paired median gain |
|---|---:|---:|
| 8 | −0.254 dB | +0.225 dB |
| 16 | +0.966 dB | +1.081 dB |
| 32 | +2.934 dB | +3.226 dB |

The increase with array size is consistent with exploiting spatial redundancy. It is also valuable that the paper discloses the adverse aggregate result at N = 8.

The N = 8 result means the method improves a typical trial while worsening aggregate squared error under the reported aggregation. Neither statistic invalidates the other. It does mean that a blanket “improves estimation” conclusion is inappropriate for this setting.

The reported 41.8% inactive fraction does not mathematically force the median to zero; it places probability mass at zero. Show the whole paired-gain distribution, active/inactive fractions, probability of harm, and a tail-error measure. Explain precisely how the twelve operating points are combined.

**P1:** report both summaries with paired uncertainty and rank-selection frequencies. Do not describe fallback as a guarantee against harm.

### A3. Path-count experiment

**Location:** Section V-D, page 6.

The decline from +7.04 dB at L = 2 to −0.12 dB at L = 16 for N = 32 is consistent with the expected bias–variance trade-off. It is useful evidence, but the qualitative principle that an overly restrictive denoiser can remove signal is established.

**P0:** specify path-gain normalization when L changes. If each path retains fixed gain variance, total received power changes with L unless explicitly compensated. State whether SNR and RSR are ensemble-defined or adjusted per realization.

**P1:** show the full L sweep, uncertainty, and selected-rank distribution. Include an oracle choice to separate structural approximation error from model-selection error. A negative value of −0.12 dB needs uncertainty before being characterized as a reliable failure.

### A4. Effective rank and the approximately half-capacity boundary

**Location:** Section V-E and Fig. 3, page 7.

The reported near-zero-gain locations, ρ = 0.588, 0.518, and 0.544, are the most promising part of Paper A. They suggest a useful normalization across array sizes. They do not yet establish a general threshold.

Missing information includes the definition of “approaches zero,” interpolation/extrapolation or regression method, uncertainty on each crossing, and the aggregation of user-specific effective ranks. Fig. 3 does not visibly bracket every reported crossing.

The noiseless effective rank contains no noise information: changing noise variance leaves ρ unchanged. Denoising benefit can nevertheless change. Singular-value gaps, angular separation, pilot conditioning, and error covariance can also matter.

**P1:** compare held-out prediction using L, L/r_max, and ρ under the same fitting budget and splits. Consider a singular-value tail-energy or gap descriptor. Show prediction error and calibration, rather than judging curve alignment visually. Examine SNR and pilot dependence before proposing a threshold.

Suggested claim:

> Normalized effective rank organizes the observed structural gains across the tested array sizes, with near-zero gains occurring in a similar range of normalized ranks.

### A5. Predictions for new channel distributions

**Location:** Section V-F, pages 7–8.

| Distribution | Predicted gain | Measured gain | Reported measured-gain 95% CI |
|---|---:|---:|---:|
| Clustered case | 1.30 dB | 1.173 dB | [1.017, 1.380] |
| Unspecified second case | 0.648 dB | 0.963 dB | [0.808, 1.086] |

The first prediction agrees reasonably with the reported uncertainty. The second lies outside the reported confidence interval. A confidence interval for measured gain is not a prediction interval, so this is not a formal rejection of the predictor. It does weaken an unqualified claim of close predictive agreement.

**P0:** identify both generators and all their parameters; publish the prediction function and exactly which data fitted it. Explain why trial counts are 276 and 266 when the general setup states 300–400.

**P1:** evaluate many held-out configurations within each distribution, not only two aggregate points. Avoid substituting f(mean ρ) for mean f(ρ) without justification. Quantify predictor uncertainty and compare against simple baselines. Both generators remain within the exponential ULA family, which the draft appropriately acknowledges.

### A6. Repeated versus one-shot projection

**Location:** Section V-G, page 8.

The reported 0.003 dB difference in mean gain is a critical ablation. It suggests that a simple final denoising stage may explain essentially the entire improvement in the tested cases.

This weakens a claim of a substantial new iterative algorithm, but strengthens a simpler practical story if one-shot processing is cheaper. A small mean difference is not proof of equivalence across operating points or tails.

**P1:** show per-condition curves, paired differences, and runtime for repeated and one-shot processing under identical rank-selection budgets. If near-equivalence persists, simplify the method and make the performance characterization the main contribution.

## 5. Paper A: technical corrections required

### A7. Specify the estimator and full-rank fallback — P0

Give the EM-GS update, initialization, noise-variance input, and stopping rule. For the paper's matrix conventions, a baseline update can be written using:

\[
Y^{(t)}=G^{(t)}S+B,\qquad
\kappa^{(t)}=2Z\odot|Y^{(t)}|/\sigma^2,
\]
\[
Q^{(t)}=Z\odot e^{j\arg Y^{(t)}}\odot
\frac{I_1(\kappa^{(t)})}{I_0(\kappa^{(t)})},\qquad
\widetilde G^{(t+1)}=(Q^{(t)}-B)S^\dagger.
\]

These equations illustrate the missing baseline specification; they are not a verification of the unpublished implementation. State exactly where the structural operation modifies this update, how zeros and large Bessel arguments are handled, and whether a single rank or user-specific ranks are selected.

Selecting full rank makes the Hankel operation the identity, up to floating-point error. It reproduces the comparator only when training data, initialization, and iteration schedule also match. If HS-GS uses only 70% of pilots and the comparator uses 100%, full rank does not give the same final estimate.

Document a clean split/select/refit procedure or explain the actual alternative. Include a validation-loss equation and a numerical identity check for the full-rank fallback.

### A8. Correct the interpretation of Eq. (18) — P0

The map H†Π_rH is one SVD-truncation/de-Hankelization step. The rank truncation generally destroys Hankel structure; restoring Hankel structure can increase rank. It is not generally an exact projection onto their intersection.

A direct numerical check with g = [1, 2, 3, 4, 5] and a 3 × 3 Hankel matrix gives re-Hankelized singular values approximately [9.6194, 0.1295, 0.0616] after an r = 1 step. The resulting matrix has rank three. This check concerns the mathematical operator, not your simulation code.

Call it a Cadzow-style denoising step, or specify repeated alternating projections and the termination criterion. Even convergence does not guarantee the nearest structured low-rank approximation. [Cadzow analysis](https://www.sciencedirect.com/science/article/abs/pii/S0024379521002627).

Low Hankel rank also permits models beyond the unit-modulus spatial exponentials in the physical ULA model. Do not equate this relaxed structural constraint with the exact geometric manifold.

### A9. Derive the reference bounds — P0

The formula U(UᵀJU)⁻¹Uᵀ is not enough to reproduce a CCRB. Supply the real parameter vector, likelihood, derivative expressions, dimensions, tangent-space basis, rank conditions, and NMSE normalization.

For unknown complex gains and unknown real spatial frequencies, each distinct, identifiable path has three real parameters. Treating angles as known gives a different bound. Rank collisions and degenerate parameterizations need care.

Clearly distinguish a bound for the physical geometric model from one for a fixed-rank Hankel model. Explain conditional versus ensemble averaging. Your caution about biased estimators is appropriate, but does not replace derivation of the plotted references.

### A10. Clarify physical scope and presentation — P0/P2

The paper studies a magnitude-only architecture, not every Rydberg receiver. Superheterodyne implementations can recover amplitude and phase. Explain how the equivalent field-magnitude measurement follows from the optical readout and what calibration is assumed. [Supplied models-and-performance paper](</Users/haatim/Desktop/Rydebrg Receivers Thesis/Rydberg Atomic Quantum Receivers for Classical WC and sensing-model and Performance.pdf>).

Correct Eq. (9)'s missing left-hand variable, the q/y inconsistency on page 4, undefined Table I labels, and unclear line styles in Fig. 2(b). Replace extended elementary examples with derivations and reproducibility details. Integrate or remove unused background references.

## 6. Paper B: analysis of the results

### B1. Training design changes the structural contrast

**Location:** Table III and Section IV-E, page 5.

| Training design | Mean reported structural gain | SD across three seeds | Defensible interpretation |
|---|---:|---:|---|
| Conventional mixed-SNR loss | +1.286 dB | 0.072 | A substantial positive contrast in these trained runs |
| Focused training on [5, 20] dB | +0.020 dB | 0.083 | A small average contrast with mixed seed signs; absence/equivalence not established |
| Balanced loss | −0.177 dB | 0.150 | Negative observed seed contrasts; reliable negativity across training randomness not established |

This is the paper's best result. It directly demonstrates sensitivity of the measured advantage to training design, assuming the arms are otherwise properly matched. It does not prove that the original structural gain was fictitious or that the prior supplied no useful information.

A structural prior can deliver a real finite-budget improvement through optimization, regularization, or sample efficiency, even if the benefit disappears with different training. That is still useful. The distinction is between a conditional practical benefit and a training-independent architectural advantage.

**P0:** frame the conclusion as training-design sensitivity. **P1:** estimate the paired change in structural contrast between designs, not just three separate point estimates. Where seed pairing is meaningful, analyze Δ_H,balanced − Δ_H,mixed and Δ_H,focused − Δ_H,mixed directly.

### B2. Loss balancing appears to give a meaningful gain

**Location:** Sections IV-A/B and Figs. 2–3, pages 3–4.

The three high-SNR gains, +1.902, +2.242, and +2.369 dB, are substantial and consistently positive. The 18 positive bin-by-seed point estimates also make the case stronger than a pooled result alone. It is good that the one interval crossing zero is disclosed.

This supports a benefit from the tested reweighting procedure in this implementation. It does not establish that low-SNR samples were “wasting capacity,” nor that no low-SNR cost is possible under other metrics, channels, or seeds.

**P0:** distinguish a measured improvement from the proposed mechanism. **P1:** evaluate the original training objective, mean NMSE, and ratio-of-sums error on held-out data, in addition to median dB gain. Positive medians in every bin do not guarantee improvement in expected squared error or rare failures.

The difference between the printed reference gaps, 2.897 − 1.000 = 1.897 dB, is near the first seed's improvement, not the three-seed mean of 2.171 dB. Label the seed/statistic used for those reference gaps. This may simply reflect different summaries rather than an arithmetic error.

### B3. The per-bin sign pattern is useful descriptive evidence

**Location:** Table II and Section IV-C, page 4.

The mixed-training means follow −, −, −, +, +, + across increasing SNR bins. This is a useful demonstration of how an aggregate statistic can hide opposite effects.

The focused values are −0.173, +0.067, and +0.259 dB in the three high-SNR bins. The [5, 10) bin changes sign relative to mixed training. Its magnitude shrinks from 0.457 to 0.173 dB, a factor of about 2.6, not an order of magnitude. Revise the statement that every bin shrinks by roughly an order of magnitude.

**P0:** provide the full balanced-training per-bin results for the same three seeds in Table III. An “earlier arm” is not sufficient to establish that the ordering survives all current training designs. Clarify whether the eighteen balanced intervals mentioned later concern structural gain or gain from balancing.

**P1:** use finer-bin sensitivity or a continuous SNR trend before making a single-crossing claim. Six bins establish only a coarse observed ordering, not a unique continuous crossing. Include uncertainty and distinguish prespecified comparisons from exploratory ones.

### B4. Aggregation changes the answer, but the mathematical explanation needs correction

**Location:** Section IV-D, page 4.

The mixed full-range contrast is positive by median and negative by ratio of sums. This is a real and useful reporting issue. However, a pooled median is not a weighted average of bin medians or bin dB gains.

Let e_0,i and e_H,i be squared channel errors, and let d_i = 10 log10(e_0,i/e_H,i). Then:

\[
\Delta_{\mathrm{RoS}}=10\log_{10}\frac{\sum_i e_{0,i}}{\sum_i e_{H,i}}
=-10\log_{10}\left(\sum_i a_i10^{-d_i/10}\right),
\qquad a_i=\frac{e_{0,i}}{\sum_j e_{0,j}}.
\]

This explains the baseline-error weighting on the linear scale. It is not a weighted arithmetic mean of d_i. The median and the ratio of sums answer different questions.

**P0:** define every statistic and the decile “contribution” calculation. Explain whether ratios use raw errors or per-trial normalized errors. Do not infer a common mechanism from sign disagreement alone.

The weak within-bin correlations are suggestive but do not rule out conditional effects or nonlinear relationships. Report sample counts and uncertainty for the correlations, and identify the seed and training arm.

### B5. The log-loss comparison is inconclusive, not evidence of equivalence

**Location:** Section IV-F, page 5.

The reported log-minus-balanced gain is +0.121 dB with SD 0.131 across three seeds. This supports “we did not resolve a clear difference,” not “the simpler loss is no better.”

For loss ℓ > 0, the derivative of log ℓ is ∇ℓ/ℓ. This changes the objective and emphasizes relative error differently; it does not guarantee equal gradient allocation across SNR. Specify the log base, stabilizing epsilon, and how near-zero errors are handled.

The log-trained models still produce strongly low-SNR-skewed gradients when evaluated under the conventional loss. **This is a useful counterexample to the draft's own proposed diagnostic:** an estimator reported to work well can still exhibit that skew. Gradient skew alone therefore cannot certify training inadequacy.

It is appropriate that the draft explicitly says the structured log-loss arm was not trained. Do not imply this fourth design has tested the structural contrast. Train that arm only if the broader four-loss comparison is worth the added scope.

### B6. Pilot-count mismatch is a useful secondary result

**Location:** Section IV-G and Fig. 4, pages 5–6.

The +2.231 dB advantage at P = 10 for matched training, and smaller +0.635 dB advantage at P = 35, support distinguishing a fixed-trained model's pilot-count generalization from a family retrained per pilot count.

These numbers depend on this training range, architecture, and statistic. They are not universal differences between “pilot efficiency” and “generalization.” Pilot efficiency can be measured under either deployment policy, provided that policy and training cost are stated.

The change from −11.27 dB at P = 20 to −11.13 dB at P = 25 is only 0.14 dB. Without paired uncertainty, do not present it as established evidence that additional measurements harm performance. Use nested pilot/noise sequences when interpreting a more-pilots comparison.

**P0:** identify the loss, seed count, training budget, and retraining status of every plotted curve; define HS-EM-GS in this manuscript. **P1:** add uncertainty, a mixed-P training control, and a train-P/test-P table at selected values if the result remains a main contribution. Otherwise move this section to supplementary material.

### B7. Distribution-shift robustness is not established by degradation alone

**Location:** scope paragraph, page 3.

The structured arm degrades by +0.48 dB versus +0.73 dB for the comparison arm. A smaller degradation does not necessarily mean a better final shifted-distribution error: a method can start worse and deteriorate less.

**P0:** identify both distributions and show absolute in-distribution and shifted NMSE for both arms, with paired uncertainty and training seeds. Until then, describe the result as a smaller observed degradation in one test, not a general robustness advantage.

## 7. Paper B: central methodological corrections

### B8. Unequal gradient shares do not prove underfitting — P0

The proposed protocol says that if gradient share is far from uniform, the least-served regime is underfitted. This implication is not valid in general. A small gradient can reflect a well-fitted regime, a flat parameterization, or cancellation; a large gradient can reflect residual noise or conflicting samples.

For normalized squared error ℓ = ||f_θ(x) − G||² / ||G||², the gradient depends on the model Jacobian as well as residual error. Large loss alone does not determine gradient magnitude or useful optimization progress.

Define the diagnostic precisely. For example, g_b = (n_b/n)∇L_b and q_b = ||g_b|| / Σ_c||g_c|| is a normalized norm share. In general Σ_b||g_b|| is not ||Σ_b g_b||, so q_b is not a literal additive fraction of the net gradient. Averaging per-example norms instead gives a different diagnostic. Adam, clipping, and parameter-group scaling further affect actual updates.

State which definition was used, the parameter blocks, norm, sample counts, checkpoints, number of batches, and uncertainty. Consider gradient alignment with the total gradient and track the diagnostic during training. Do not name it “89.7% of the gradient” without qualification.

Equal share is not intrinsically optimal. It is a chosen diagnostic target. A uniform SNR distribution does not require uniform gradient norms at an optimum.

### B9. Reweighting changes the objective; focusing changes the distribution — P0/P1

Mixed and balanced risks are different objectives:

\[
R_{\mathrm{mixed}}(\theta)=\mathbb E[\ell_\theta],\qquad
R_{\mathrm{balanced}}(\theta)=\mathbb E[w(b)\ell_\theta].
\]

Focusing also changes the training distribution and number of high-SNR examples at a fixed total data budget. These are legitimate interventions, but they do not isolate undertraining from objective alignment, sample allocation, implicit regularization, or optimization geometry.

The two controls are not “unrelated”: both increase relative emphasis on the high-SNR evaluation region. Their agreement strengthens the case for training-design sensitivity; it does not uniquely identify a causal mechanism.

**Required addition:** train the conventional arms longer with validation-based stopping and a reasonable learning-rate sensitivity check. Compare fixed-budget and approximately converged results, using identical validation rules within each comparison. Thirteen epochs is not proof of inadequate training, but it is insufficient to certify adequacy without learning curves.

If the conventional models converge on their own objective and the contrast still changes under weighting, the conclusion is primarily about objective dependence. If extra optimization removes the contrast on the same objective, that more directly supports an undertraining explanation. Either outcome can support a useful paper.

### B10. Define the structural intervention and its implementation — P0

The manuscript never specifies the Hankel operator, target rank, rank selection, relaxation strength, or placement relative to gating, filtering, data consistency, and attention. This is the intervention being evaluated; it cannot be left implicit.

Provide pseudocode, all ranks, and whether any choice uses true L or the true channel. Explain whether gradients pass through complex SVD, are stopped, or use an approximation, and how repeated singular values are handled. These choices can directly affect the claimed training mechanism.

List parameter counts and compute for both structured/unstructured arms and all attribution controls. Explain whether weights are tied across layers and how shared initialization is paired. If the operator is H†Π_rH, apply Paper A's correction about exact projection.

### B11. Separate test-set uncertainty from training-seed uncertainty — P0

Bootstrapping 2,000 test realizations gives uncertainty conditional on trained networks. It does not create more than three independent training runs. If 2,000 is the total across six bins, each bin contains roughly one-sixth of that number, not 2,000; state actual counts.

The draft appropriately reports seed spread separately, but mean − 2 SD is neither a 95% confidence interval for the mean nor a calibrated generalization guarantee. As a diagnostic calculation, using the rounded mean/SD and an ordinary two-sided Student-t interval with 2 degrees of freedom gives:

| Quantity | Mean ± seed SD, dB | Illustrative 95% interval for the seed mean, dB |
|---|---:|---:|
| Conventional structural contrast | 1.286 ± 0.072 | [1.107, 1.465] |
| Focused structural contrast | 0.020 ± 0.083 | [−0.186, 0.226] |
| Balanced structural contrast | −0.177 ± 0.150 | [−0.550, 0.196] |
| Gain from balancing | 2.171 ± 0.241 | [1.572, 2.770] |
| Log loss minus balanced loss | 0.121 ± 0.131 | [−0.204, 0.446] |

These intervals assume independent, approximately normally distributed seed-level summaries and are **illustrative, not a definitive reanalysis**. Three runs cannot validate those assumptions, and printed values are rounded. Nevertheless, they show why positive conventional gain and balancing benefit are more strongly supported than claims of reliable negative structural gain or loss equivalence.

Use paired seed-level contrasts where possible and preserve paired test realizations during resampling. A hierarchical analysis can represent both uncertainty sources, but cannot compensate for too few independent seeds. Add runs for the central contrasts; select the number using a practically meaningful precision target rather than treating any fixed count as sufficient.

To claim “absent,” define an equivalence margin before examining new results and test whether uncertainty lies within it. To claim “no better,” use an appropriate equivalence/noninferiority question or say no clear difference was resolved. For the eighteen cellwise intervals, distinguish descriptive individual intervals from simultaneous inference.

### B12. Component ablations are not a unique causal decomposition — P0/P1

Fig. 1 assigns 0.147 dB to the filter and 3.198 dB to the Transformer. This can represent one sequential ablation path. It does not uniquely allocate the total gain because components can interact and results can depend on the order of addition.

The claimed 96% is approximately 3.198/3.345, a fraction of an additive dB difference, not a fraction of MSE reduction, information, or causal importance. Replace it with “most of the gain along this ablation sequence.” The small filter parameter count does not prove that the filter is never capacity-limited.

The +0.920 dB unrolled-versus-post-processing result is interesting, but a ten-layer learned estimator versus one Transformer block can differ in depth, parameter count, compute, and initialization. Specify the matching. Add an equal-depth/equal-budget post-processing control if you retain a causal claim about unrolling itself.

A four-arm filter/no-filter × attention/no-attention experiment under a common training protocol would reveal interactions more directly. Otherwise retain the existing ablation with narrower wording. Replace “unclaimed headroom” with “gap to genie-aided LS,” since the reference is not a bound.

### B13. Finish citations, reproducibility, and claims — P0/P2

The visible TODO on page 1 can be resolved. The intended paper is **Abu Shafin Mohammad Mahdee Jameel, Akshay Malhotra, Aly El Gamal, and Shahab Hamidi-Rad, “Deep OFDM Channel Estimation: Capturing Frequency Recurrence,” arXiv:2401.05436 (2024)**. Its Section IV-C explicitly compares SNR-restricted training and reports the relevant high-/low-SNR trade-off. Use the verified preprint entry or verify the final journal metadata separately. [Verified paper and Section IV-C](https://arxiv.org/html/2401.05436v1#S4.SS3).

Replace the EM-GS citation to [7] alone with the relevant modern EM-GS source. Add the source for the structural denoising operation and explain its relationship to Paper A.

Give optimizer, batch size, learning-rate schedule, checkpoint rule, train/validation/test separation, randomization, parameter initialization, and actual compute. Specify how the pre-training calibration m(b) is measured, which model supplies it, whether weights are common across arms, any stabilizer/clipping, and whether calibration data are separate from evaluation data. Bin edges and calibration are design choices; “no tuning” is too strong.

Define the genie-aided LS estimator mathematically, including whether the supplied phase is arg(GS+B) or arg(GS+B+W). Those yield different references. Do not present beating it as proof that the model learned geometry.

If “pre-registered” is retained, provide a dated record specifying the prediction, metric, data, and analysis. If it was an informal prediction, call it that. Remove autobiographical credibility claims such as “the first casualty” and “an author's attempt to keep it”; the controls should carry the argument.

## 8. Proposed submission-ready claims and organization

These are suggested formulations to adapt after verifying the corresponding implementation and results, not replacements for missing experiments.

### Paper A

**Possible title:** “Adaptive Hankel Denoising for Magnitude-Only Rydberg Channel Estimation: Benefits and Limits.”

**Contribution statement:**

> We study rank-adaptive Hankel denoising for EM-GS channel estimates under a magnitude-only Rydberg receiver model. Paired simulations characterize how its benefit varies with array size and multipath complexity. We evaluate normalized effective rank as a descriptor of this variation and identify regimes where imposing structure provides little benefit or increases error.

**Recommended organization:** concise system model; complete estimator and rank selection; structural interpretation and any derivation; reproducible experiments; predictor validation; limitations. Move elementary SVD and complex-number explanations to thesis background material.

The paper must either establish useful prediction beyond simple path-count baselines or offer another substantial result. Cosmetic changes alone will not resolve its novelty concern.

### Paper B

**Possible title:** “Training-Design Sensitivity of Structural-Prior Gains in Unrolled Rydberg Channel Estimation.”

**Contribution statement:**

> We evaluate the incremental benefit of a Hankel structural operation under three matched training designs. In the tested setting, the positive high-SNR contrast under conventional mixed-SNR training becomes small under focused training and negative in the observed balanced-loss runs. These results show that the estimated architectural benefit depends on training design and aggregation, motivating explicit controls for both in structural ablations.

**Recommended organization:** scoped question and related work; exact model/architecture/intervention; experimental design and statistics; central training-design contrast; evidence about loss allocation and convergence; metric sensitivity; limitations. Place component attribution, pilot-count transfer, and additional loss comparisons in supplementary material unless they are needed to support the main conclusion.

### Wording replacements

| Current type of claim | More defensible formulation |
|---|---|
| “The training pathology manufactures the gain.” | “The measured gain is sensitive to the training design.” |
| “The least-gradient regime is underfitted.” | “Gradient imbalance motivates checking regime-specific fit and convergence.” |
| “What survives is attributable to the prior.” | “The surviving contrast measures the incremental effect under the revised training protocol.” |
| “Positive, absent, negative.” | “Positive under conventional training, near zero on average under focused training, and negative in the observed balanced runs.” |
| “The log-domain loss is no better.” | “The three-seed comparison does not resolve a clear difference.” |
| “The prior buys robustness.” | “The prior shows a smaller degradation in the reported shift experiment.” |
| “The half-capacity rule predicts performance.” | “A similar near-zero-gain region is observed across the tested array sizes.” |
| “Exact projection onto the structural model.” | “Cadzow-style Hankel denoising,” unless exact feasibility is actually established |

## 9. Prioritized experimental plan

### Minimum work for Paper A

| Priority | Work | What it resolves | Completion criterion |
|---|---|---|---|
| P0 | Recover complete estimator, split/refit protocol, and metric definitions | Reproducibility and fairness | An independent reader can implement every reported arm |
| P0 | Audit full-rank identity and the implemented structural map | Exact fallback and feasibility claims | Identity test passes under matched conditions; operator description matches code |
| P0 | Derive or remove unsupported bound curves | Theoretical validity | J, U, assumptions, normalization, and numerical checks are available |
| P1 | Compare repeated, one-shot, fixed-rank, and oracle-rank variants | Source of performance gain | Paired estimates and runtime under equal budgets |
| P1 | Validate ρ against simpler predictors | Main novelty | Independent test configurations with reported prediction error and uncertainty |
| P1 | Add reference/array mismatch and explain N = 8 failures | Practical relevance | Absolute error and harm rates across a documented perturbation range |

If resources are limited, prefer a smaller reproducible study over more operating points with undocumented methodology. If the CCRB cannot be verified, remove its curve and claims rather than leaving an unauditable theory section.

### Minimum work for Paper B

| Priority | Work | What it resolves | Completion criterion |
|---|---|---|---|
| P0 | Define structural operation, gradients, calibration, and all training details | Meaning of the intervention | Exact structured/unstructured implementations are documented |
| P0 | Reframe causal claims and statistical language | Overstatement | No gradient-only adequacy criterion or unsupported equivalence claim |
| P0 | Recompute paired summaries with training-seed uncertainty | Reliability of near-zero/negative results | Seed-level data and appropriate intervals accompany each central contrast |
| P1 | Run longer conventional training with validation-based selection | Undertraining versus objective dependence | Learning curves and converged/fixed-budget comparisons |
| P1 | Add independent seeds for the central 2 × 3 design | Stability of training-design interaction | Precision meets a declared practical margin, or conclusions remain explicitly exploratory |
| P1 | Repeat a selected contrast under another N, path distribution, or model family | Scope of the finding | A separately specified replication, not a retuned favorable case |
| P1 | Test adaptive versus unconditional structure if making claims about priors generally | Prior versus implementation choice | The result is scoped to the actual operator or survives alternatives |
| P2 | Add structured log-loss arm, mixed-P training, and full factorial attribution | Secondary conclusions | Include only if these claims remain in the main paper |

Start with the existing trained runs and raw paired errors. Several major issues can be resolved by correct analysis and narrower wording before paying for more training.

### Small shared benchmark for both papers

At one fixed configuration, compare EM-GS, one-shot adaptive Hankel denoising, unstructured unrolling, and structured unrolling under conventional and balanced training. Reuse the same test realizations and report the same statistics. Add selected channel-complexity levels only after the base comparison is verified.

This would establish whether the two papers' explanations are compatible under matched conditions. It should not be presented as already demonstrated by comparing numbers across the current drafts.

## 10. Data and reproducibility package

Prepare the following alongside each submission:

- A configuration file for every table row and figure series, including all random seeds and checkpoint identifiers.
- Channel generation, power normalization, pilot generation, reference-field construction, and SNR/RSR definitions.
- Exact estimator implementations and a script regenerating manuscript tables and figures from saved results.
- Separate training, validation, calibration, and test identifiers; disclose any exploratory reuse of a test set and evaluate final claims on a fresh set.
- Per-trial channel energy, SNR, L, ρ where applicable, selected rank, baseline error, proposed-method error, and runtime.
- For learned methods: seed, loss, training sample count, training steps, stopping rule, optimizer, architecture flags, and checkpoint.
- Saved gradient diagnostics with an explicit mathematical definition and measurement checkpoint.
- Bootstrap/resampling code preserving paired comparisons, bin membership, and repeated-measure dependencies.
- A provenance note for figures or experiments shared between manuscripts, with cross-references and clear distinct contributions.

For neural results, do not pool seed × test-trial observations as though they were independent training replications. If the same channel appears with several noise draws or pilot lengths, retain that grouping in uncertainty calculations.

Reliable evaluation with few training runs is a broader methodological issue; a relevant example advocating interval estimates and careful aggregation is [Agarwal et al., Statistical Precipice](https://arxiv.org/abs/2108.13264). Its application is reinforcement learning, so use it as methodological context rather than direct evidence about Rydberg estimators.

## 11. Submission strategy

**Prioritize Paper B if choosing one manuscript to develop first.** Its central observation is more distinctive and already supported by multiple training interventions. Its best current claim is a scoped empirical result about training-design sensitivity, not a universal causal explanation of structural priors.

Paper A can become a focused signal-processing paper if the adaptive estimator is fully specified and the effective-rank characterization survives proper predictive validation. If one-shot denoising remains equivalent, accept the simpler method and invest effort in understanding its useful region.

Two separate submissions are defensible only if their central questions, core experiments, and conclusions remain distinct and shared material is transparently cross-referenced. Otherwise, one stronger combined study may be preferable to two papers with modest standalone novelty. This is a scientific scope recommendation; venue-specific length and submission rules still need to be checked once a target is chosen.

Neither paper inherently requires a hardware experiment to be publishable as signal-processing research. Both need explicit architecture scope and realistic limitations. A broad claim of Rydberg-specific practical superiority would require substantially stronger physical validation.

## 12. Final readiness checklist

### Paper A

- [ ] Complete algorithm, initialization, rank selection, and split/refit details.
- [ ] Correct description of Hankel denoising and full-rank fallback.
- [ ] Reproducible bound derivations or removal of unverifiable curves.
- [ ] Defined NMSE, gain, pooling, and confidence intervals.
- [ ] Power normalization verified across path-count experiments.
- [ ] One-shot and oracle controls included.
- [ ] Effective-rank predictor and both held-out generators fully specified.
- [ ] Prediction compared against simpler alternatives on fresh configurations.
- [ ] Physical scope, formatting errors, and references corrected.

### Paper B

- [ ] Exact structural intervention and differentiability treatment documented.
- [ ] Gradient diagnostic defined; gradient imbalance not treated as proof of underfitting.
- [ ] Training-design dependence separated from causal mechanism claims.
- [ ] Convergence and training-budget evidence supplied.
- [ ] Test uncertainty separated from training-seed uncertainty.
- [ ] “Absent,” “negative,” and “no better” claims calibrated to the evidence.
- [ ] Balanced per-bin results match the runs in the central table.
- [ ] Aggregation formulas and decile contributions corrected.
- [ ] Log-loss, pilot-transfer, and robustness claims appropriately scoped.
- [ ] TODO citation, EM-GS attribution, calibration details, and checkpoint rules resolved.
- [ ] Shared material with Paper A identified and cross-referenced.

**The most valuable next step is to audit and export the existing experiment definitions and paired results. That will determine which findings already survive scrutiny and which require additional simulation or training.**
