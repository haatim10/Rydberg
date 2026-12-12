# Five-page Rydberg letter handoff

This branch collects the December 11–12 NMSE experiments and the analysis material
for a five-page IEEE Communications Letters or IEEE Signal Processing Letters
submission. The experiments are complete. The current author draft has yet to
incorporate the latest figures and revisions listed below.

## Professor's requests and current evidence

| Request | Evidence | Result |
| --- | --- | --- |
| Compare the learned receiver's filter choices on the same cases at three reference strengths | [Primary filter figure](../../output/learned_filter_variants/learned_filter_variants_nmse.png), [zoomed differences](../../output/learned_filter_variants/learned_filter_variants_zoom.png), [protocol](../../output/learned_filter_variants/protocol.json) | Adapt the threshold `tau` and keep the mixing weight `beta` fixed to isolate the main effect. This reduced mean NMSE by 1.81 dB against the tested fixed schedule. Making `beta` adaptive changed every cell by under 0.002 dB. The adaptive-threshold arm beat the matched OptShrink arm in 22 of 33 cells by 0.66 dB on average. OptShrink led some mid-SNR cells. |
| Check additional HS-GS Hankel sweeps | [Sweep figure](../../output/hs_gs_sweep_comparison/hs_gs_sweeps_nmse.png), [NMSE table](../../output/hs_gs_sweep_comparison/nmse.csv) | One sweep had the lowest mean NMSE in all nine settings tested against four and eight sweeps. Use one sweep in the main comparison. The dedicated sweep figure is retained as supporting evidence. |
| Compare the receiver designs fairly | [Matched NMSE figure](../../output/matched_receiver_nmse/matched_receiver_nmse.png), [protocol](../../output/matched_receiver_nmse/protocol.json) | Sparse + EM led from −10 through 5 dB at 5, 12, and 20 dB reference. HS-GS led much of the mid-to-upper range. At 15 dB the learned receiver and HS-GS were close and both beat Sparse + EM. |
| Plot NMSE versus user count | [Six-panel PDF](../../output/nmse_scaling/nmse_vs_users.pdf), [source experiment](../../output/frozen_user_transfer_20261106/README.txt) | Replotted 3, 4, 6, and 8 users at 32 elements and 30 pilots. Error increased with user count for both methods. Sparse + EM held up better under the tested increase in load. |
| Plot NMSE versus receiver elements | [Six-panel PDF](../../output/nmse_scaling/nmse_vs_elements.pdf), [protocol](../../output/nmse_scaling/array_protocol.json) | Evaluated 32, 64, and 128 elements at 3 users and 30 pilots. Both methods improved at −5 dB SNR as elements were added. Sparse + EM benefited more at 5 dB SNR. At 15 dB SNR the learned receiver had lower mean NMSE at all three sizes for both reference strengths. |
| Include convergence and mathematical complexity | [Proofs and complexity draft](../../paper/letter_analysis/draft_sections/analysis_descent_boundedness_complexity.tex), [analysis folder](../../paper/letter_analysis/README.md) | Relaxed EM decreases the Rician loss for full-row-rank pilots with `0 < gamma < 2`. The combined EM–Hankel stages have a boundedness proof in the Hankel-weighted norm. The full receiver uses a fixed number of stages. Include the assumptions behind the operation count. |
| Give Sparse + EM a short subsection | [Sparse solver](../../tcom_runtime_bypass_20261017/sparse_fast.py), [matched settings](../../output/matched_receiver_nmse/protocol.json) | The implementation is complete and the author draft has an empty subsection. Use `G = A X`, with a steering dictionary `A`, a Rician E-step, and soft-thresholded updates of the angle coefficients `X` in the penalized M-step. Our contribution here is the adaptation to referenced magnitude measurements. |

The main comparison uses 32 elements, 3 users, 30 Gaussian pilots, and a reference
fixed across pilot slots. It covers −10 to 15 dB aggregate SNR in 2.5 dB steps,
with reference strengths of 5, 12, and 20 dB relative to one user's power. Each
setting balances 2, 4, and random 3–7 paths and uses the same test observations
across methods. The two scaling figures use −5, 5, and 15 dB SNR and 5 and 20 dB
references. The three learned fits were trained with 3 users and 32 elements;
both scaling experiments reuse those weights. The extra users reduce the pilot
support per user and the reference strength relative to the total signal. The
sparse settings are fixed across array sizes within an SNR/reference cell.

## Supporting experiments

| Study | Evidence | Result |
| --- | --- | --- |
| Sharper smooth shrinkage, exponent 4 versus 2 | [Plot](../../output/hankel_exponent_comparison/hankel_exponents_nmse.png) | The sharper filter usually increased NMSE when it reused the controller trained with exponent 2. |
| Sparse + EM estimate as a learned warm start | [Plot](../../output/sparse_learned_cascade/sparse_learned_cascade_nmse.pdf), [summary](../../output/sparse_learned_cascade/summary.json), [full-start check](../../output/sparse_learned_cascade/full_start_check.json) | Eight sparse rounds followed by ten learned stages beat the standard learned receiver by 0.05 dB on average through 5 dB, and trailed Sparse + EM by 0.70 dB. Even the completed sparse estimate became 0.67 dB worse after the learned stages. |
| Learned Hankel guidance inside the sparse update | [Plot](../../output/guided_sparse_nmse/guided_sparse_nmse.pdf), [summary](../../output/guided_sparse_nmse/summary.json), [protocol](../../output/guided_sparse_nmse/protocol.json) | With the same sparse update budget, `eta=1.5` improved on `eta=0` in 20 of 21 low-SNR cells. The mean gain was 0.056 dB and the best cell gained 0.143 dB. Above 5 dB the hybrid returns the original learned output. The experiment reused the matched bank. |

Three-phase pilots were considered and set aside before testing. The URformer
reproduction remains prior evidence and did not recover the published accuracy.
See the [earlier experiment guide](../followups_20261211/README.md) for those
branches and results.

## Manuscript status

- Replace Table I and measured runtime claims with NMSE figures. The four primary
  figures are the matched filters, matched receivers, user count, and receiver
  elements. Keep the mathematical operation count brief.
- Add the Sparse + EM subsection and the full-stage boundedness argument. The
  manuscript's term “linearized initialization” should describe the
  reference-anchored spectral initializer used in these experiments. Align its
  pilot, SNR, reference, and NMSE definitions with each figure.
- Center the claim on learning adaptive Hankel filtering from withheld pilot
  magnitudes. The 1.81 dB matched comparison with fixed filtering is the main
  evidence for what learning contributes. Report the operating ranges where
  the classical methods lead.
- The latest author PDF is held separately as `Channel_Estimation_Rydberg-4.pdf`.
  The [analysis directory](../../paper/letter_analysis/README.md) includes older
  previews and math for reference. These previews precede the latest figures.

## Reproduce from this checkout

Run these commands from the repository root in a Python environment with NumPy,
SciPy, PyTorch, and Matplotlib. The figure scripts read the saved evidence. They
need no model training or original multi-gigabyte datasets.

```sh
python output/learned_filter_variants/plot.py
python output/learned_filter_variants/plot_detail.py
python output/matched_receiver_nmse/plot.py
python output/nmse_scaling/plot.py users
python output/nmse_scaling/plot.py elements
```

| Re-run for accuracy | Command |
| --- | --- |
| Sweep counts | `python output/hs_gs_sweep_comparison/run.py` |
| Matched filters | `python output/learned_filter_variants/run.py` |
| Matched receivers | `python output/matched_receiver_nmse/run.py` |
| Receiver elements | `python output/nmse_scaling/run_arrays.py` |
| Shrinkage exponent | `python output/hankel_exponent_comparison/compare.py` |
| Sparse warm starts | `python output/sparse_learned_cascade/compare.py`, then `python output/sparse_learned_cascade/full_start_check.py` |
| Guidance inside the sparse fit | `python output/guided_sparse_nmse/compare_guidance.py` |

To regenerate all studies, follow that table's order. This branch includes the
[three selected checkpoints](../../results/tcom_pilot_em_20261018/checkpoints/context30)
through its base. It also includes per-case error energies in the study
directories. The six-panel user plot reads a compact subset of those archived
errors and checks the cell means against the original table. The array runner
regenerates its base observations from the saved protocol and checks the
32-element errors and channel energies against that subset. The earlier raw
observation archives remain in the [local file inventory](../followups_20261211/local_only_files.csv).
