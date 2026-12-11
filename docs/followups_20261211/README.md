# Receiver comparisons and follow-up checks

These are the saved November experiments. Each study records its own observations, operating conditions, and timing protocol. Use each study's table for comparisons within that study.

| Study | Saved evidence |
| --- | --- |
| Affine GDAP, Fast GDAP, hard Hankel, sparse EM and the proposed receiver | [Report](../../output/gdap_comparison_20261102/comparison_report.txt), [per-condition table](../../output/gdap_comparison_20261102/comparison_table.csv), [implementation](../../gdap_comparison), [protocol and detailed results](../../results/gdap_comparison_20261102) |
| Longer rank search and negative SNR | [Longer search](../../results/gdap_long_search_20261102), [negative-SNR results](../../results/gdap_negative_snr_20261102), [negative-SNR timing](../../output/negative_snr_runtime_20261103) |
| Shifting the angles off the grid | [Report and figure](../../output/grid_mismatch_quick_20261102), [simulation](../../grid_mismatch_quick_20261102/run.py) |
| Reusing the trained core with 3, 4, 6 or 8 users | [Results and scope](../../output/frozen_user_transfer_20261106/README.txt), [per-setting results](../../output/frozen_user_transfer_20261106/by_setting.csv) |
| OptShrink comparison using 30 pilots | [Results](../../output/optshrink_final30_20261124/RESULTS.txt), [protocol](../../output/optshrink_final30_20261124/protocol.json), [summary](../../output/optshrink_final30_20261124/summary.json) |
| Controller inputs, initialization, array size and approximations | [Reviewer checks](../../output/reviewer_checks_frozen_20261124/RESULTS.txt), [scripts and saved measurements](../../output/reviewer_checks_frozen_20261124) |

The [receiver checkpoints](../../results/tcom_pilot_em_20261018/checkpoints/context30) are the three selected fits used by the follow-ups. Their checksums are recorded in the [transfer protocol](../../output/frozen_user_transfer_20261106/protocol.json). The [GDAP implementation](../../gdap_comparison) includes its upstream license.

## Reproduction layout

From the repository root, run `python -m pytest -q tests/test_gdap_algorithms.py tests/test_gdap_controls.py` for the focused GDAP checks. The saved experiments used the original folder layout. To use the scripts under `output/` that refer to that layout, check out this branch at `work/tmp/Rydberg_gdap` and copy the specific study directory from the checkout's `output/` into `work/output/` before running its scripts. This keeps their original source fingerprints valid. Use a fresh working copy for new runs.

The [local file inventory](local_only_files.csv) lists raw observations, per-draw arrays and replay files retained on the research machine, with sizes and SHA-256 checksums. A replay that reads one of these files needs the matching local file or a regenerated copy. The compact OptShrink and reviewer-check arrays are included alongside their scripts. Earlier experiments have a [separate local file inventory](../archive_20261030/local_only_files.csv).
