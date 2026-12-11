# What the paper does and where it can be published

## The paper in plain language

The paper asks a methodological question rather than proposing another large neural network:

> If a structural rule improves a trained estimator, how much of that apparent gain belongs to the rule, and how much depends on the way the network was trained?

It studies a magnitude-only Rydberg channel estimator. One network contains a fixed Hankel low-rank step and the other does not. Under the usual wide-SNR loss, the Hankel step appears to help strongly at high SNR. The paper then gives the high-SNR region more influence in two different ways and repeats the same comparison.

The main result is that the measured structural gain moves by more than 1 dB under both alternative training designs. The endpoint estimates under focused and balanced training remain uncertain with three seeds, but the paired changes from conventional training are clear in the stored data. The paper also shows that the structural step hurts at low SNR and helps at high SNR, so a single pooled score can hide the trade or even change sign when the pooling rule changes.

The contribution is therefore an **evaluation and attribution result**. It is not primarily a new Rydberg receiver, a new URformer architecture, or proof that structural priors are useless.

## Is the idea publishable?

**Yes, the core idea is publishable.** It is timely, technically relevant, and unusually honest: it tests a favorable result on the author's own estimator and shows that the attribution is sensitive to training design. The per-bin analysis, paired controls, and distinction between test-set and training-seed uncertainty give the paper more substance than a simple negative result.

The present evidence is strongest for this claim:

> For this architecture, simulation model, and 13-epoch budget, the measured value assigned to the fixed Hankel step is strongly training-design dependent.

It is not yet strong enough for a general claim about structural priors, Rydberg receivers, or undertraining. The paper currently uses one learned architecture, one main system configuration, three seeds, simulations only, and no longer-training control.

## Most realistic venue options

### 1. IEEE Open Journal of Signal Processing - short paper

This is the best fit for the current seven-page methodological paper. OJSP explicitly accepts short papers of up to eight pages plus one reference page, and the work is fundamentally about signal-processing evaluation of a learning-based estimator. Its review emphasizes novelty and correctness rather than requiring a full transactions-scale experimental program.

Official guidance: <https://signalprocessingsociety.org/publications-resources/ieee-open-journal-signal-processing/information-authors-ojsp>

### 2. IEEE Transactions on Machine Learning in Communications and Networking

This is the strongest thematic fit: its scope explicitly includes machine learning for channel estimation and performance evaluation of learning techniques in communication systems. It is also likely to expect broader evidence. Before targeting it, add the longer-training control, more seeds, and preferably a second estimator or architecture. It is fully open access; the official 2026 APC is US$2,160.

Official scope and policy: <https://www.comsoc.org/publications/journals/ieee-tmlcn/policies-guidelines>

### 3. IEEE Open Journal of the Communications Society

OJ-COMS has a broad communications and signal-processing scope, no page limit, and welcomes novel methods and studies. It is a plausible route if the paper is expanded with convergence and cross-architecture evidence. It is fully open access; the official 2026 APC is US$2,160.

Official policy: <https://www.comsoc.org/publications/journals/ieee-ojcoms/policies-guidelines>

### 4. IEEE Transactions on Wireless Communications

Channel estimation, AI-powered wireless communications, and quantum communications are within scope, and the 13-page submission limit can accommodate an expanded study. However, this is an ambitious target for the current evidence. A convincing submission would need broader configurations, more seeds, a convergence/compute-matched control, and preferably a second model or measured-data component.

Official scope and policy: <https://www.comsoc.org/publications/journals/ieee-twc>

### Not suitable in the current form: SPL or WCL

IEEE Signal Processing Letters permits only five pages total, with at most four pages of technical content plus one page of references. IEEE Wireless Communications Letters also uses a five-page ceiling. The present seven-page argument would lose the controls and caveats that make it credible if forced into that format. A separate, much narrower letter could report only the central paired experiment, but the current complete paper should not be compressed that far.

Official policies: <https://signalprocessingsociety.org/publications-resources/ieee-signal-processing-letters>, <https://www.comsoc.org/publications/journals/ieee-wcl/policies-guidelines>

## Experiments that would most improve acceptance prospects

1. **Run the convergence control.** Train the conventional-loss networks for substantially longer under a matched selection rule. This separates a finite-budget effect from an objective-design effect.
2. **Increase the number of seeds.** Five seeds would be a meaningful improvement; ten would make the seed-level uncertainty much more credible.
3. **Repeat the control on a second estimator.** Even one simpler unrolled or black-box channel estimator would show that the finding is not unique to this URformer implementation.
4. **Verify and document seed pairing.** Preserve the exact mapping of initialization, data order, and evaluation worlds across designs.
5. **Move or replicate the pilot study.** It currently uses one training seed. Either repeat it or move it to supplementary material so it does not weaken the central three-seed story.
6. **Publish a clean reproduction bundle.** Include every configuration, selected epoch, checkpoint hash, scoring script, and a one-command table/figure rebuild.

## Recommendation

For the current project, target an **OJSP short paper** after adding the longer-training control and, if compute allows, two more seeds. If a second architecture can also be tested, expand the work and consider **TMLCN**. The paper has a credible publication path, but its value comes from careful attribution and transparent limits; broad claims would make it easier to reject, not easier to publish.
