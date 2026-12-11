PAPER 2 - Does a Structural Rule Really Help?
==============================================

Main file:  haatim_thesisproj2.tex
Class:      IEEEtran (journal), built in with Overleaf
Build:      pdflatex twice.  No bibtex -- the bibliography is a manual
            thebibliography block inside the .tex.
Result:     8 pages, zero errors, zero undefined references, zero
            undefined citations.

Figures (all in fig/):
  fig1_attribution.pdf        Fig. 1  where the gain over EM-GS comes from
  fig5_allcells.pdf           Fig. 2  every SNR bin, every training seed
  fig4_pilots_three_way.pdf   Fig. 3  pilot efficiency vs pilot-count
                                      generalization

Overleaf: New Project -> Upload Project -> this zip.  Set
haatim_thesisproj2.tex as the main document.  Recompile.


What this paper says
--------------------
Adding a structural constraint inside a trained channel estimator usually
makes it better, and the improvement is usually credited to the
constraint.  This paper asks whether that credit is earned.

The training loss averages the error over samples spanning a wide SNR
range. Errors at low SNR are much bigger numbers, so those samples can
have much more influence on the update than cleaner samples.

The paper proposes a control: measure where the training influence goes,
give the high-SNR region more influence, retrain BOTH networks, and compare
them again. Applied to our Hankel-structured estimator, the measured
structural gain changes by more than 1 dB. The paired per-seed change is the
result; the endpoint values are not separated from zero on three seeds.
The experiment establishes training-design sensitivity, not a particular
undertraining mechanism.


Written to match Paper 1
------------------------
Same plain style: short sentences, worked numbers, every term explained
before it is used. The abstract follows a background, method, result and
conclusion order. The introduction has one background paragraph, one
motivation paragraph and one contributions paragraph. The physical readout,
channel, pilots, reference field, unrolling, training loss, gradient share and
structural step are each defined from scratch. There is also a worked
arithmetic example for why low-SNR samples decide the average. There are no
forward references -- every section reads without pointing at a later one.


One result worth knowing about
------------------------------
Balancing the loss improves ALL EIGHTEEN bin-by-seed point estimates,
including the two bins the correction penalises most heavily (their weights are
divided by about 18 and 9).  That differs from the published work on the
same remedy, which reports the expected trade where it examines that
regime.

The paper states this as a contrast, with three caveats that must travel
with it: the metric differs (they measure block error rate, we measure
channel-estimation error), the mechanism differs (their weights update
every epoch, ours are fixed before training), and the sizes are not
directly comparable.


Still open, and needing a person
--------------------------------
1. The pilot-count study uses one training seed. Xiao et al.'s published
   pilot-count discussion does not specify whether a separate network was
   retrained for each pilot count; the manuscript now presents this as a
   reporting ambiguity, not as a novelty claim or criticism.
2. The convergence control has not been run. Thirteen epochs with early
   stopping is a fixed budget, not a proof of adequacy.  If longer
   training on the conventional objective removed the contrast, that
   would support an undertraining explanation; if it did not, the result
   is about the choice of objective.  The paper states plainly that the
   two readings are not currently separated.


Source note
-----------
This folder is a self-contained revision. It contains the LaTeX source and
the three figure PDFs used by the compiled manuscript.
