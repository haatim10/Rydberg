# Revision notes for Paper 1

## Verification status

The revised numerical claims come from 27,300 fresh paired Monte Carlo trials across 73 operating cells, plus 2,400 CRLB/CCRB evaluations on the principal-figure channel realizations. The focused implementation suite passed 99 tests. The vectorized verification solver agreed with the production estimator to numerical precision, and representative stored trials were replayed through the original solver.

## Main corrections made

- Replaced the abstract's universal effective-rank claim with the conclusions supported by the matched experiments.
- Corrected SNR to aggregate multiuser signal power divided by complex-noise variance.
- Added the EM-GS update equations and stated that HS-GS uses the same measurement update.
- Stated the actual structural implementation: four Cadzow sweeps after every update, with finite sweeps treated as a heuristic rather than an exact physical projection.
- Corrected rank selection: deterministic 70/30 fitting/validation columns, one rank shared across users, and a final restart using all pilots.
- Defined ratio-of-sums NMSE separately from paired-median gain and added trial counts and confidence intervals.
- Replaced the old effective-rank figure with a configuration-matched comparison and added normalized path count as a competing descriptor.
- Replaced the projection-placement conclusion with matched-sweep controls.
- Added alternative-distribution normalization, timing conditions, user-experiment pilot counts, and explicit limitations.
- Integrated the independently regenerated plots and compiled the manuscript successfully in IEEEtran format.

## Interleaving conclusion

A projection applied once after EM-GS does not generally produce the same estimate as an interleaved projection. The old four-sweep-interleaved versus one-sweep-final comparison gives -0.012 dB with a 95% interval of [-0.049, 0.034] dB, but it changes both placement and sweep count. When the number of Cadzow sweeps per application is matched, interleaving improves the mean of the six per-SNR paired medians by 0.204 dB for four sweeps and 0.239 dB for one sweep. Interleaving therefore has a modest verified accuracy advantage in this design, at additional computational cost.

## Publication assessment

The manuscript has publication scope as a reproducible empirical study of when low-rank Hankel structure helps magnitude-only Rydberg channel estimation. Its strongest supported contribution is the combination of a receiver-usable held-out rank selector, independently verified gains and failure regimes, and a controlled study of projection placement. The results do not support a universal effective-rank threshold, and simulation evidence alone cannot establish literature novelty or acceptance.

Before submission, the closest learned and structured phase-retrieval baselines should be compared under the same measurement model and compute budget. Hardware or measured-channel validation would substantially strengthen the paper. If those additions are unavailable, the submission should be framed explicitly as a simulation and methodology paper with the limitations retained in the revised text.

## Files

- `haatim_hsgs_letter_revised.tex`: revised source.
- `haatim_hsgs_letter_revised.pdf`: compiled eight-page manuscript.
- `fig/`: the system figure and independently regenerated result figures.
- The complete independent verification report and trial artifacts are in `../paper1_independent_verification/`.
