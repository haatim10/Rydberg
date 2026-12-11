PRESENTATION FIGURE: -10 TO 15 dB

Use matched_nmse_minus10_to15.png for the slide, or the vector PDF/SVG.
This is the one-sweep Rician HS-GS matched comparison against EM-GS and
the adapted ISIT GDAP/Fast GDAP algorithms. Four curves represent three
algorithm families. The four-sweep HS-GS version is a separate backup.

These are existing audited results, cropped to the requested six measured
SNRs: -10, -5, 0, 5, 10, 15 dB. No simulations, estimators or statistics changed.
Straight connecting segments join measured points; no curve smoothing is used.
The shaded negative-SNR region is from the separately frozen extension.

Same channel realizations, pilots, known reference, noisy observations and
spectral initialization for the methods. N=32, K=3, P=30. Reference strengths
5, 12 and 20 dB are separate panels. Each point is an equal average of three
condition-level dB NMSE scores: 2 paths, 4 paths and random 3-7 paths, each
using 128 channels. The same physical channels are reused across SNR.

Every method has 100 final updates. Each structured method separately selects
rank 1-16 using held-out Rician likelihood: 21 fitting pilots, 9 validation
pilots, 25 updates per candidate, then restart/refit on all 30 pilots.
One-sweep HS-GS matches the number of Hankel projection sweeps per update in
GDAP/Fast GDAP; this does not make their intrinsic operations or costs identical.

The displayed HS-GS variants use Rician likelihood rank selection. The original
manuscript's default four-sweep HS-GS used amplitude-error selection, so neither
displayed variant is an unchanged reproduction of that historical default.
GDAP/Fast GDAP are adaptations to the noisy affine multiuser system model,
not reproductions of the original ISIT paper's noiseless model.

This focused figure addresses the requested classical-method comparison.
It does not establish superiority over Sparse + EM or evaluate the learned
receiver. Keep the broader benchmark available when discussing those claims.

Source: ../gdap_classical_focus_20261102/curve_values.csv
Underlying audit/protocol bindings: ../gdap_classical_focus_20261102/focused_comparison.json
Exact displayed values: plotted_values.csv
Output and source checksums: plot_manifest.json
ISIT paper: https://doi.org/10.1109/ISIT63088.2025.11195637
