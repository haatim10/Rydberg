# Rydberg repository context

Reviewed 2026-09-14 through the GitHub connector. This is a source/documentation review, not a fresh reproduction or independent validation of numerical results. No repository files were modified.

## Branches and authority

- `main`, `8e3792d6f8ae5682ae8847b93e00a21c862b9661`: early simulation stack and stopped Track-A Fig. 5 study (635 complete trials/SNR, convergence false). This is NOT the full current research state.
- `track-a-cui-reproduction`: later Fig. 5–8 reproduction and channel-model audits.
- `track-b-ula-channel-estimation`: geometric ULA channel estimation, structural estimators and sweeps.
- `report-corrections` and `claude/adversarial-audit-gs6iid`: manuscripts, standalone Hankel experiments, mathematical audits/corrections.
- `claude/new-paper-implementation-fs4ako`, `e07303a4d7f09fbf947b9d0d662a326abd64bcc7`: broadest recent research branch reviewed; classical work, URformer, training controls, and September 14 Paper 2 revisions.
- `paper1-restructure`, `aafd3d403af23ca70b81240b672edcd8d137d7cf`: separate advisor-oriented Paper 1 restructure. Do not assume merged into the broader research branch.

Current status authority: `reports/p22/review_response.md` and the actual manuscripts. `trackD_urformer/README.md` still says not trained, and `reports/WORK_LOG.md` and `docs/structure-vs-training.md` preserve superseded claims. Read dates and subsequent corrections before quoting them.

## Scientific and code flow

Core observation: Z = |G S + B + W|, amplitude rather than intensity. G is the atomic-domain channel, S known pilots, B known reference, W complex Gaussian noise. Strong-reference linearization is a separate baseline obtained from the same observation.

1. `rydberg_sim/config.py`, `rng.py`: configuration, deterministic independent component streams.
2. `channel.py`: sparse geometric ULA, G=cH, spatial frequency psi=pi*sin(theta). `channel_cui.py`: separate Cui clustered detection model.
3. `pilots.py`, `qam.py`, `reference.py`, `calibration.py`, `forward.py`: generate pilots/data/reference, calibrate powers, generate observations. Total multiuser SNR and single-user RSR must not be confused.
4. `spectral.py`, `gs.py`, `baselines.py`: canonical z=|M^H u+b+w| solvers. Detection uses M=A and unknown symbols; channel estimation uses row-wise conjugation adapters M=S, u=conj(g_n), b=conj(B[n]).
5. `crlb.py`, `linearised_crlb.py`, later bound scripts: distinguish Cui's implemented complex formulation, real-coordinate magnitude FIM, linearized bound, and geometric constrained bound. These are not interchangeable.
6. `metrics.py`, `confidence.py`, `monte_carlo.py`: immutable paired trial worlds, checkpoint/resume, raw energies/counts, pooled NMSE and BER. Different SNR points use independent deterministic worlds.
7. Drivers and scripts write `results/`; plotting/report scripts and LaTeX manuscripts consume those stores.

Track A: known channel, unknown QAM symbols; reproduce Cui with GS, EM-GS, genie ZF and bounds. Track B: known pilots, unknown geometric channel. Track C estimate-then-detect is reserved in the original harness. Track D: trained unrolled channel estimation on the existing geometric model.

## Classical structural work / Paper 1

`rydberg_sim/track_b_proposed.py`: exact EM-GS updates interleaved with per-user-column Hankel lifting, truncated SVD, anti-diagonal averaging (Cadzow). `hs_gs_auto` selects a shared rank via held-out pilots. Classical default uses four Cadzow sweeps. At the rank ceiling the constraint can become inactive.

`trackB_hankel_emgs/`: isolated paired baseline-versus-Hankel experiments, array-size/path-count sweeps, ablations, verification and saved stores.

`paper/paper1/haatim_hsgs_letter.tex`: when structure helps depends on aperture/effective rank and statistic. Current abstract reports approximately +2.93 dB at N=32 and -0.25 dB at N=8 in summed squared error, versus +0.225 dB paired median at N=8. Do not blend experiment families/configurations. Low Hankel rank is a broader model than physical unit-circle ULA exponentials; avoid repeating older exact-equivalence claims. Finite Cadzow processing is not an exact projection onto the physical channel manifold.

`AUDIT_REPORT.md`: historical CCRB theta-versus-psi bug, inconsistent slow/fast formulations and ineffective validation were audited and corrected; review it before interpreting older bound figures. This review did not independently reverify fixes.

## Learned work / Paper 2

`trackD_urformer/urformer.py`: ten-layer unrolling; predicted field -> restored phase -> learned Bessel-like filter with gate -> fixed differentiable LS -> optional Hankel operation -> Transformer residual. Hankel gradients use a straight-through estimator. Gated variants exist but the principal Paper 2 contrast uses unconditional fixed-rank-7, one-pass processing. It differs from the classical adaptive-rank/four-pass operator.

`dataset.py`, `train.py`, `stage1.py`–`stage5.py` and later `scratch/p17*`/scoring scripts handle data, training, ablation and controlled reruns. Preserve explicit spectral initialization: historical scripts accidentally used the random default, invalidating a subset of experiments. Withdrawn results stay excluded.

Latest manuscript: `wip/spl2/haatim_structural_priors_evaluation.tex`, titled Training-Design Sensitivity of Structural-Prior Gains in Unrolled Channel Estimation for Rydberg Atomic Receivers. The wip location does not imply its September 14 contents are the old withdrawn draft.

Current central three-seed contrast at SNR>=5: conventional +1.286 dB; focused approximately +0.020; balanced approximately -0.177. Latest review emphasizes paired changes: focused minus conventional -1.267 dB (95% seed CI [-1.574,-0.959]); balanced minus conventional -1.463 ([-1.908,-1.018]). Individual focused/balanced seed intervals include zero: do not claim established absence/harm across seeds. Three-seed t intervals assume normality that cannot be checked well here.

Balanced loss improvement +2.171 dB is a transfer/adaptation of prior work, not discovery of SNR loss imbalance. Gradient-norm shares are a diagnostic, not proof of underfitting. Log versus balanced loss does not resolve a difference (registered equivalence margin separately stated). Pilot-count retraining and generalization are distinct evaluations.

Latest documented outstanding work includes longer-training controls, more seeds, factorial component ablations, adaptive versus unconditional structure, a shared classical/learned benchmark, reproducibility packaging, and deferred Paper 1 mathematical/control issues. User has requested understanding only; none of that work was launched.
