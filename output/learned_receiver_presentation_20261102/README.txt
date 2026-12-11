LEARNED RECEIVER PRESENTATION: -10 TO 15 dB

Use learned_receiver_nmse_minus10_to15.png as the primary slide figure.
The BER companion is learned_receiver_ber_minus10_to15.png. Both are also
provided as vector PDF and SVG. PNG exports are 3840 x 2160 (16:9).

The six curves are the complete learned receiver, Sparse + EM, one-sweep
HS-GS with Rician rank selection, EM-GS, and the affine/noisy multiuser
adaptations of ISIT GDAP and Fast GDAP. The complete receiver is emphasized
in dark blue. No separate learned-core curve is drawn because its NMSE and
BER equal the complete receiver exactly throughout all 54 displayed conditions.

SCOPE OF THE LEARNED RESULT
In this SNR range, the frozen complete receiver returns its learned core.
This view tests that operating regime; it does not demonstrate the benefits
of the receiver's high-SNR recovery policy. It must not be presented as an
ablation isolating recovery, or as evidence of universal performance gains.
Learned-family scores average three frozen fitted models' metrics; predictions
are not averaged into an ensemble. No models were retrained for this plot.

MATCHED OBSERVATIONS AND METRICS
N=32 antennas, K=3 users, P=30 pilots; reference strengths 5, 12 and 20 dB.
Measured SNRs are -10, -5, 0, 5, 10 and 15 dB. All methods share physical
channels, pilots, known reference, noise variance and noisy observations.
BER uses the same data observations and joint Rician detector.
Each plotted point equally averages three path-regime condition scores:
2 paths, 4 paths and random 3-7 paths, with 128 channels per condition.
NMSE averages condition-level dB values; BER averages bit-error rates.
There are 54 displayed conditions and 6,912 coupled SNR cases on 1,152
independent physical channels. Reusing channels across SNR does not add
independent channels. The negative-SNR band is a separately frozen extension.
These are straight segments between measured points, not smoothed curves.

METHOD SETTINGS
EM-GS, HS-GS, GDAP and Fast GDAP use 100 final updates. The three rank-based
methods independently search ranks 1-16 using held-out Rician likelihood:
first 21 pilots for fitting, last 9 for validation, 25 updates per candidate,
then restart/refit on all 30 pilots. HS-GS uses one Hankel sweep per update,
matching the sweep count in the adapted GDAP methods; optimizer and intrinsic
computational costs still differ. The original paper's default four-sweep
HS-GS used amplitude validation, so this is a matched Rician-selection control.
The learned receiver retains its frozen learned stages and operational policy.
Sparse + EM retains its condition-selected inner/outer budgets and noise-scaled
complex L1 penalty in an angle-grid generalized-EM estimator. Neither is
described as having the 100-update/rank-search budget of the classical controls.
This figure does not compare runtime or establish a likelihood-only ablation.

PROVENANCE AND VERIFICATION
All six methods come from the already audited extended_plot_values.json in
../gdap_comparison_20261102. Every plotted value is independently recomputed
from the original main and negative-SNR summary JSON files. The exact data
are in plotted_values.csv; source, audit, protocol, script and output hashes
are recorded in plot_manifest.json. All 216 values and actual plotted line
arrays are checked. Existing exports and scientific inputs remain unchanged.
Reproduce with: python make_plot.py
ISIT reference: https://doi.org/10.1109/ISIT63088.2025.11195637
