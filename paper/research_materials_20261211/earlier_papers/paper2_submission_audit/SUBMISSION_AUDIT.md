# Paper 2 submission audit

**Manuscript reviewed:** `haatim_thesisproj2.pdf` (7 pages; SHA-256 `5507b8aa4e46ecc5331e90c1b97c5d688b1ab8d56bbecf6f05d590ed8860d61b`)

**Repository reviewed:** `tmp/Rydberg`, including Paper 2 planning notes, experiment reports, scored JSON, training/evaluation code, and the Git-stored `paper/thesisproj2` package.

**Bottom line:** The paper has a defensible and interesting central result, and its headline numerical table reproduces from the repository. It is **not submission-ready yet**. Three issues should be treated as blockers: the preregistration description is inaccurate, the causal language is stronger than the finite-budget experiment supports, and the pilot-count subsection does not disclose that its results are single-seed. The exact source has now been located on the remote `paper2-style` branch.

## 1. Submission decision

### Must fix before submission

1. **Correct the preregistration claim.** The manuscript says, “Every experiment in this paper was pre-registered” and later says every record was written before the corresponding runs. The repository explicitly says P30 and P31 were **re-registrations**, made after invalid-initialization arms had already revealed the relevant outcomes. This is a provenance error, not a stylistic preference.

2. **Edit the correct manuscript branch.** The current `codex` checkout contains an older, shorter Paper 2. The report supplied after the initial audit identifies `paper2-style`; after fetching it, `origin/paper2-style:paper/thesisproj2/haatim_thesisproj2.pdf` matches the attachment byte-for-byte. All submission edits should therefore start from `origin/paper2-style` (currently `fb663c5`), not from the current checkout's older Paper 2.

3. **Narrow the causal claim.** The data establish that the measured Hankel-step contrast changes by more than 1 dB when the training distribution or objective changes. They do not establish that conventional training is inadequate, that the structural gain is an artifact, or that the corrected designs “remove” an imbalance in an optimal sense. The paper itself concedes that longer conventional training was not run.

4. **Label the pilot-count results as single-seed.** The repository’s Paper 2 thesis notes explicitly say the `+2.231 dB` and pilot-count results remain single-seed. The manuscript’s general statement that central experiments use three seeds does not adequately flag this exception where the pilot results are presented.

5. **Add the missing direct prior work on mixed-SNR channel-estimation training.** Gao et al. explicitly report that, when channel-estimation networks are trained jointly over multiple SNRs, ordinary MSE lets low-SNR samples overwhelm high-SNR samples and they introduce an SNR-weighted loss. That is closer to the present application than the detection/decoding citation alone. It does not remove the paper’s attribution question, but it narrows the novelty claim.

6. **Disclose the URformer adaptations.** The implementation is inspired by Xiao et al., not a reproduction: it uses the repository’s geometric ULA channel, `K=3` rather than 4, 80,000 rather than 20,000 training samples, a different epoch budget, and a repository-specific RSR convention. The manuscript should state this explicitly and avoid allowing “URformer after [3]” to imply a faithful reimplementation of that paper’s entire experiment.

### Strongly recommended

7. Report the one-standard-error checkpoint rule and selected epochs in the experimental setup or supplement. Compared arms sometimes use different selected epochs; that is legitimate, but it must be visible.

8. Treat the `n=3` seed-level tests as exploratory/fragile. The arithmetic is correct, but all seed intervals and paired tests have two degrees of freedom and rely on an uncheckable normality assumption. Keep effect sizes and intervals primary; de-emphasize p-values.

9. Replace “the exact derivative ... becomes meaningless” with technically precise language: the truncated-SVD derivative is undefined at repeated singular values and can be ill-conditioned near small singular-value gaps.

10. Update the Jameel reference from its 2024 arXiv form to the published IEEE Communications Letters article, and cite the superheterodyne amplitude/phase claim directly.

## 2. What was verified successfully

### Central result and uncertainty

The following values in the manuscript agree with `reports/p22/paired_contrasts.json`. I independently recomputed the sample means, sample standard deviations, two-sided 95% Student-t intervals, t statistics, and two-sided p-values from the stored per-seed values.

| Quantity | Stored seed values (dB) | Independent result | Status |
|---|---:|---:|---|
| Conventional structural gain | 1.2088, 1.3514, 1.2984 | mean 1.2862; CI [1.1071, 1.4653] | verified |
| Focused structural gain | 0.0778, 0.0568, -0.0755 | mean 0.0197; CI [-0.1868, 0.2262] | verified |
| Balanced structural gain | -0.0818, -0.0985, -0.3496 | mean -0.1766; CI [-0.5493, 0.1961] | verified |
| Focused minus conventional | -1.1310, -1.2946, -1.3739 | mean -1.2665; CI [-1.5742, -0.9588]; p=0.00317 | verified |
| Balanced minus conventional | -1.2905, -1.4499, -1.6480 | mean -1.4628; CI [-1.9077, -1.0179]; p=0.00496 | verified |
| Balanced-loss performance gain | 1.9024, 2.2427, 2.3691 | mean 2.1714; CI [1.5718, 2.7710] | verified |
| Log loss minus balanced loss | 0.2278, -0.0252, 0.1595 | mean 0.1207; CI [-0.2044, 0.4458] | verified |

The manuscript correctly distinguishes the paired changes from the endpoint estimates: the paired changes exclude zero, while the focused and balanced endpoint intervals do not.

### Per-bin and diagnostic claims

The repository supports the following manuscript claims:

- conventional per-bin structural-gain means: `-0.120, -0.400, -0.293, +0.457, +1.403, +2.290 dB`;
- focused means over the three high-SNR bins: `-0.173, +0.067, +0.259 dB`;
- balanced means: `-0.233, -0.703, -0.944, -0.692, -0.241, +0.567 dB`;
- all 18 balanced-versus-conventional loss cells are positive, with 17 individual test-set intervals excluding zero;
- 89.7% of the conventional-loss gradient-norm share lies below 5 dB, with a max/min span of 30.0;
- balancing reduces the measured span to 1.9 and the below-5-dB share to 0.427;
- log-loss shares are 0.317–0.329 below 5 dB, with spans 3.37–3.87;
- evaluating log-trained models under the conventional loss restores a highly skewed measured share (0.906–0.911 below 5 dB; span 40.2–42.2);
- the worst two baseline-error deciles carry 51.2% of total squared error and contribute -0.134 dB;
- the pooling-rule examples and their sign disagreement reproduce from the stored reports;
- the Hankel step is active in every layer and on every evaluated trial in the reported unconditional arm.

### Architecture and implementation claims

Code inspection supports these statements:

- the structured and unstructured networks have equal trainable-parameter counts (1,586,900);
- the Hankel step adds no trainable parameter in the unconditional arm;
- it is inserted between the least-squares update and Transformer residual in every unrolled layer;
- the reported operator is one alternating rank-truncation/Hankelization sweep with fixed rank 7 and is not idempotent in general;
- the forward pass uses the actual operator while the backward pass uses a straight-through identity gradient: `G_lin + (proj - G_lin).detach()`;
- training uses the per-sample normalized squared error averaged over samples; the balanced arm uses fixed precomputed bin weights.

### Other numerical claims

The repository also supports:

- total gain over EM-GS `+3.345 dB`, with `+0.147 dB` added by the filter along the chosen ablation path and the remaining `+3.198 dB` added after the Transformer;
- internal unrolling over a post-hoc Transformer: `+0.920 dB`, test-set interval `[+0.888,+0.988]`, 86.5% trial wins;
- pilot-count values `+2.231 dB` at `P=10`, `+0.635 dB` at `P=35`, and the reported 5-dB NMSE values. These are supported as stored results but are single-seed.

## 3. Claims requiring correction or qualification

### A. Preregistration versus re-registration

The draft’s blanket claim is contradicted by the project record:

- `reports/WORK_LOG.md` states that P30 and P31 “will be labelled re-registrations, not registrations” because invalid random-initialization runs had already produced the key contrasts.
- Git-tracked `reports/p20/PART_B_C3.md` begins: “Every verdict in this document is a RE-REGISTRATION.”
- Git-tracked `reports/p21/PART_B_C4.md` begins with the same disclosure and lists the already-seen values.

Suggested replacement for the setup:

> We recorded predictions, thresholds, and scoring rules before each valid-arm batch was run. Most were prospective preregistrations. The balanced-structural and log-loss batches were re-registrations: invalid random-initialization arms had already revealed related outcomes, and those prior values are disclosed in the accompanying records. We therefore treat these two tests as weaker than blind prospective tests.

Suggested replacement for the data statement:

> The accompanying repository identifies each record as a prospective registration or a re-registration, preserves the information available when it was written, and reports failed predictions as well as successful ones.

Do not say “every experiment was pre-registered.” Also avoid presenting retrospective diagnostics—such as the decile and rank-correlation analyses—as preregistered unless a matching prospective record is identified.

### B. Training-design dependence versus causal undertraining

The strongest justified conclusion is:

> Under a fixed 13-epoch budget, the measured structural contrast is highly sensitive to the training distribution and loss: paired changes from conventional training are -1.267 and -1.463 dB across the three matched seed labels.

Claims that go beyond the evidence include:

- “the network is not trained as well [at high SNR] as it could be” as an established fact;
- “the constraint helps most where the network was least trained” as an established mechanism;
- “with the imbalance removed” as though either intervention establishes an optimal or neutral allocation;
- “nothing changed but how training distributed its effort” when the focused arm changes the training distribution and the balanced arm changes the objective.

Safer replacement:

> The architecture, training-sample budget, seed labels, and evaluation set were held fixed. We changed either the training SNR distribution or the loss weighting, each of which increased the relative influence of high-SNR samples.

The limitations section already contains the correct distinction between undertraining, objective alignment, and sample allocation. Bring that caution forward into the abstract and introduction.

### C. Three-seed pairing

The paired calculation is arithmetically valid, but the manuscript should state what “paired” means. Confirm and document that seed `i` produces matched initialization, data order/worlds, and schedule across every compared design. If a seed label merely numbers independent runs, pairing is not justified. The reports support matching for the newer valid-arm batches, but the repository notes a historical driver difference for one earlier seed; preserve the final unified-run provenance in the supplement.

Recommended wording:

> Seed-level contrasts are paired by a prespecified mapping of identical initialization and data-stream seeds. With only three pairs, the t intervals and p-values assume approximate normality that cannot be checked; we therefore emphasize the paired effect sizes and intervals.

### D. Equivalence language

The log-versus-balanced 95% t interval lies within the registered ±0.50-dB margin. Describe this as meeting the **registered practical-equivalence rule under the t-model assumptions**, not as broad proof that the methods are equivalent. The manuscript’s follow-up sentence (“the three-seed comparison simply does not resolve a difference”) is appropriately cautious and should remain.

### E. Pilot-count subsection

Add “single training seed” in the first sentence and the figure caption. Also keep the distinction between matched retraining and cross-pilot generalization. The draft’s statement that Xiao et al. do not specify whether Figure 4 retrains per pilot count is accurate: their text says only that NMSE is plotted against pilot transmissions at 5 dB and does not state the training protocol for each point.

### F. Truncated-SVD derivative

Replace:

> terms ... become meaningless when two singular values are close together

with:

> derivatives of the truncated SVD are undefined at repeated singular values and can be numerically ill-conditioned when singular-value gaps are small; we therefore use a straight-through identity gradient while retaining the exact forward operator.

This is both more precise and easier to defend.

## 4. Literature and citation audit

### Verified

- **Xiao et al.** The title, authors, IEEE Signal Processing Letters volume/pages, and 2026 publication are correct. The paper proposes the URformer with a learnable filter, stabilizing gate, and channel Transformer. Its pilot-count discussion does not specify whether a new model is trained for each pilot count. DOI: <https://doi.org/10.1109/LSP.2026.3685170>.
- **Cui et al.** The “Towards Atomic MIMO Receivers” bibliographic data and use of EM-GS for biased phase retrieval are consistent with the cited work. Preprint: <https://arxiv.org/abs/2404.04864>.
- **Wiesmayr et al.** The paper describes low-SNR domination of aggregate training loss across an SNR range and proposes SNR deweighting; it also reports a roughly 0.54-dB BLER gain in its evaluated setting. Preprint: <https://arxiv.org/abs/2210.14103>.
- **Jameel et al.** The restricted-SNR training tradeoff cited by the draft is supported. Replace the preprint-only entry with the published form: *IEEE Communications Letters*, vol. 28, no. 3, pp. 562–566, March 2024, DOI <https://doi.org/10.1109/LCOMM.2024.3350369>.
- **Xu et al.** The cited channel model uses `K=3` and a path count sampled uniformly from 3 to 7 in its simulation. DOI: <https://doi.org/10.1109/LWC.2025.3584040>.

### Add or revise

1. Cite **J. Gao et al., “An Attention-Aided Deep Learning Framework for Massive MIMO Channel Estimation”** when stating that ordinary MSE across mixed SNRs overwhelms high-SNR samples. Its Section V-C makes this point directly for channel estimation and uses an SNR-weighted loss. Preprint: <https://arxiv.org/abs/2108.09430>.

2. Cite **M. Jing et al., “Atomic Superheterodyne Receiver Based on Microwave-Dressed Rydberg Spectroscopy,” Nature Physics 16, 911–915 (2020)** for the superheterodyne amplitude/phase statement: <https://www.nature.com/articles/s41567-020-0918-5>.

3. Narrow “this has become a standard method” to “deep unfolding is widely used” unless a channel-estimation survey is added.

4. Avoid saying that Wiesmayr’s statement proves the convention is “unexamined” or defines the paper’s novelty gap. It establishes that the issue was recognized, not that no prior work studied attribution. A targeted search found no obvious prior paper asking this exact attribution question, but absence cannot be established from the current search. Use “we study this attribution consequence” rather than “this is the gap.”

## 5. Reproducibility and source-control audit

### Exact source located after the initial audit

The supplied `REPORT.md` identifies a separate `paper2-style` branch. Fetching that branch resolves the apparent source mismatch:

- attachment hash: `5507b8aa...0d61b`;
- `origin/paper2-style:paper/thesisproj2/haatim_thesisproj2.pdf`: the same `5507b8aa...0d61b` hash;
- current `codex` `HEAD:paper/thesisproj2/haatim_thesisproj2.pdf`: older hash `8d629f96...f49`.

The report is therefore the provenance record for the attached draft, and the exact TeX is preserved on `origin/paper2-style` (current tip `fb663c5`). Create a branch or worktree from that tip before revising the manuscript. Do not edit the older Paper 2 source in the current `codex` checkout.

### Reproducibility bundle to include

- exact manuscript TeX and all three figure PDFs;
- environment/package lock or container specification;
- immutable mapping from every manuscript number to a scored JSON field;
- per-run config, selected epoch, checkpoint hash, and data/initialization seed;
- prospective registrations and re-registrations, labeled separately;
- scripts that reproduce Tables I–II and Figures 1–3 from stored results;
- a README with one clean build command and one numerical verification command.

The existing `scripts/submission_gate.sh` is generic enough to accept a manuscript stem, but its documented use and existing evidence concern Paper 1. Run it on the final Paper 2 source from the `paper2-style` lineage, and add Paper 2-specific checks for the preregistration wording, bibliography metadata, page limit, and source/PDF synchronization.

## 6. Presentation and layout review

The rendered PDF has no clipping, broken glyphs, or unreadable figures. Tables and confidence intervals remain legible at normal zoom. The main visual issue is density:

- the title occupies three large lines;
- the abstract is unusually long and split into many short paragraphs;
- page 1 is text-heavy before the technical model begins;
- Table I is compact but readable;
- the references fit cleanly, with ordinary unused space at the end of the second column.

For an IEEE letter submission, reduce the abstract to roughly 150–200 words and remove the worked two-sample example from the introduction or compress it to one sentence/equation. This will improve pace and may recover a page.

## 7. Suggested revised abstract

> Adding a structural operator to an unrolled channel estimator is often credited with the improvement observed over an otherwise identical network. We test whether that attribution is stable to the training design for magnitude-only channel estimation in a simulated Rydberg atomic receiver. Under the conventional normalized-error objective, 89.7% of the measured gradient-norm share lies below 5 dB. We therefore retrain both structured and unstructured networks using either a focused 5–20-dB training distribution or a fixed SNR-balanced loss, while holding the architecture, sample budget, seed mapping, and evaluation set fixed. Across three matched seed pairs, the structural gain above 5 dB is 1.286 dB under conventional training, 0.020 dB under focused training, and -0.177 dB under the balanced loss. The paired changes from conventional training are -1.267 dB and -1.463 dB; their seed-level 95% t intervals exclude zero, whereas the focused and balanced endpoint intervals include zero. Balancing the loss also improves the unstructured estimator by 2.171 dB on average. These simulation results show that the measured value assigned to this Hankel step is strongly training-design dependent; they do not distinguish undertraining from objective alignment or sample allocation.

This version preserves the central result, removes the unsupported mechanism claim, and makes the endpoint/paired-contrast distinction explicit.

## 8. Final submission checklist

- [ ] Create the revision branch/worktree from `origin/paper2-style` and rebuild it reproducibly.
- [ ] Replace blanket preregistration language with registration/re-registration disclosure.
- [ ] Add the already-observed invalid-arm values to the public provenance record or supplement.
- [ ] Label pilot-count results and Figure 3 as single-seed.
- [ ] Add Gao et al. and Jing et al.; update Jameel to the journal citation.
- [ ] State URformer/channel-model deviations from Xiao et al.
- [ ] Report checkpoint selection rule and selected epochs.
- [ ] Verify that seed pairing is identical across all compared designs.
- [ ] Make effect sizes/intervals primary and p-values secondary.
- [ ] Replace causal undertraining language with training-design-dependence language.
- [ ] Shorten the abstract and introduction.
- [ ] Run a clean Paper 2 build and submission gate; visually inspect every rendered page.
- [ ] Confirm venue page limit, anonymization, data/code policy, and supplementary-material rules.

## 9. Overall assessment

The manuscript’s strongest contribution is methodological: a structural-prior gain that appears stable under one training objective moves by more than a decibel under two alternative training designs, and the per-bin pattern explains why a pooled number can be misleading. That result is supported by the stored experiments. The paper will be substantially more credible if it presents this as a sensitivity/attribution result, fully discloses the re-registrations and single-seed pilot study, and avoids claiming that one specific optimization mechanism has been proven.
