"""Write protocol.json before any calibration or test run."""
import json
from hashlib import sha256

import numpy as np

from common import HERE, REPO, PROTOCOL
from tcom_start_ablation_20261020.starts import SEEDS, adaptive_path

matched = json.loads((REPO / "output/matched_receiver_nmse/protocol.json").read_text())
sparse = matched["sparse_settings_by_reference_and_snr"]
refs, snrs = [5, 12, 20], [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0]
proto = {
    "purpose": "Pilot-only calibration of one shared threshold multiplier c per SNR/reference setting.",
    "array_elements": 32, "users": 3, "input_pilots": 30, "withheld_pilots_calibration": 9,
    "pilots": "complex Gaussian CN(0,1)", "reference": "LOS reference fixed across pilot slots",
    "snr": "aggregate SNR, sigma2 = K / SNR", "reference_strength": "relative to one user's power",
    "snr_db": snrs, "reference_db": refs,
    "path_groups": ["2", "4", "random 3-7"],
    "calibration_seed": 20261213101, "calibration_draws_per_path": 48,
    "test_seed": 20261213102, "test_draws_per_path": 48,
    "seed_note": "Both seeds are new. The Fig. 2 / oracle bank used 20261211082 (and 20261211081 "
                 "for the filter-variant calibration); neither is reused.",
    "grid_c": np.logspace(-3, 2, 33).tolist(),
    "identity_option": True,
    "c_definition": "tau = c * ||H||_F / sqrt(q), q = min(17, 16) = 16 (sahure/math.py:86)",
    "override_scope": "One c per setting, shared by all users, all 10 stages and the three fits. "
                      "Spectral initializer, Rician EM, learned step sizes and the controller's beta unchanged.",
    "calibration_score": "Exact Rician NLL (sahure.math.nll) of |G_hat S_w + B_w| on the 9 withheld "
                         "magnitudes, mean over elements and pilots per case, mean per path group, "
                         "then equal average over the three path groups and the three fits. Lowest wins; "
                         "ties go to the first candidate in grid order.",
    "calibration_truth": "make_anchor(truth=False); no channel is loaded during calibration.",
    "test_nmse": "Pool squared error and channel energy within each path group and fit, convert to dB, "
                 "average equally (output/matched_receiver_nmse/plot.py:16-17).",
    "bootstrap": "2000 resamples of matched test cases stratified by path group, percentile 95% CI, "
                 "numpy seed 20261213.",
    "checkpoints_sha256": {str(s): sha256(adaptive_path(s).read_bytes()).hexdigest() for s in SEEDS},
    "sparse_em": {"source": "output/matched_receiver_nmse/protocol.json",
                  "source_sha256": sha256((REPO / "output/matched_receiver_nmse/protocol.json").read_bytes()).hexdigest(),
                  "settings": {f"{r}/{s:g}": sparse[f"{r}/{s:g}"] for r in refs for s in snrs}},
    "test_genie_reference": "After the schedule is frozen, the test-truth-best constant c is also computed "
                            "on the test set as a genie reference (diagnostic only, never a method).",
}
PROTOCOL.write_text(json.dumps(proto, indent=2) + "\n")
print(sha256(PROTOCOL.read_bytes()).hexdigest())
