FOCUSED CLASSICAL COMPARISON: EM-GS, HS-GS AND THE ISIT FAMILY

Start with primary_nmse_minus10_to20.png, then primary_nmse_minus10_to60.png.
Every figure is available in PNG, PDF and SVG. These are new focused views of
already audited saved results, not new experiments.

WHY FOUR CURVES FOR THREE FAMILIES
EM-GS is exact Rician EM with 100 updates. HS-GS is the four-Hankel-sweep
version in the primary views. The ISIT family contains both GDAP and Fast GDAP,
adapted to the same noisy affine multiuser model. No learned controller,
complete learned receiver, sparse baseline or known-channel curve is included.

IMPORTANT HS-GS LABEL
The displayed HS-GS uses held-out Rician likelihood for rank selection, as do
the adapted ISIT methods. The original paper's HS-GS baseline used amplitude
validation for rank selection. These matched-control curves must not be
presented as an unchanged reproduction of that original published baseline.

ONE-SWEEP COMPANION
Files beginning one_sweep_companion replace four-sweep HS-GS with one-sweep
HS-GS. This matches the one Hankel sweep in each GDAP/Fast-GDAP update. Four
sweeps do more structural work per update; equal update counts alone do not
mean equal computational effort. Likelihood and optimizer differences remain.

MATCHED SETTINGS AND SCOPE
N=32, K=3, P=30. Same physical channels, pilots, reference and noisy observations.
All shown estimators use 100 final updates. Each structured method independently
selects rank 1-16 with 25 candidate updates, first 21 pilots for fitting and
last 9 for Rician validation, then restarts on all 30 pilots. EM-GS has no rank.
Reference strengths are 5/12/20 dB. Each curve averages the three path regimes
(2 paths, 4 paths, random 3-7 paths), with 128 paired channels per condition.
NMSE is the mean of condition-level dB scores; BER averages their bit-error rates.

The original 0-60 dB study has 153 settings. The separately requested -10/-5 dB
extension adds 18 settings on the SAME anchors: 171 settings and 21,888 coupled
SNR cases on 1,152 independent channels. The extension does not change original
primary tests or add independent channels. Shading identifies the added range.
Zero observed BER is marked with downward triangles at 1e-6; that display level
is not an estimated positive BER or a confidence bound.

RUNTIME
Runtime figures use the already completed current-host timing windows for the
original 0-60 dB grid only. Markers are the larger of the two window p90s; short
segments connect window values. Rank search, initialization and refit are
included where applicable; decoding, data generation and model loading are
excluded. A p90 is not a hard deadline. runtime_values.csv also retains the
original ordinary-SNR and weak-reference regional timing values.

PROVENANCE AND VERIFICATION
focused_comparison.json binds these views to the audited source summaries,
protocols, timing windows and audits by SHA-256. Every plotted point is checked
against its source JSON values. curve_values.csv and runtime_values.csv retain
exact numerical values. Existing exports, scientific code and audits are unchanged.
Reproduce from the isolated checkout: python -m gdap_comparison.classical_focus
ISIT reference: https://doi.org/10.1109/ISIT63088.2025.11195637
