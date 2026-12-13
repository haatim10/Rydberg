"""Part A gates G1-G3 for the oracle-tau diagnostic (no oracle runs here)."""
import json
import time

import numpy as np
import torch

from core import (REPO, OUT, SEEDS, REFS, SNRS, PATHS, DRAWS, load_models, setting_data,
                  context, run, sq_error, energy, fig2_stat)

from core import stage  # noqa: E402
from sahure.math import hankel, smooth_shrink, unhankel  # noqa: E402

torch.set_num_threads(1)


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_models()
    saved = np.load(REPO / "output/matched_receiver_nmse/nmse_data.npz")
    snr_all = list(saved["snr_db"]); ref_all = list(saved["reference_db"])
    report = dict(G1={}, G2={}, G3={})
    g1_worst = 0.0
    g2_point_worst = 0.0
    g2_trial_worst = 0.0
    g3a_worst = 0.0
    g3b = {}
    t0 = time.perf_counter()
    for ref in REFS:
        for snr in SNRS:
            obs, truth = setting_data(ref, snr)
            ctx = context(obs)
            en = energy(truth).numpy()
            i, j = ref_all.index(ref), snr_all.index(snr)
            np.testing.assert_allclose(en, saved["channel_power"][i].reshape(-1), rtol=1e-12)
            for k, model in enumerate(models):
                direct = model(*obs.args())
                # G1: our re-expression with controller tau, and with the controller's
                # own tau fed back through the override, both vs. unmodified forward.
                g_ours, rels, _ = run(model, ctx, trace=True)
                g_pass = run(model, ctx, c=rels)
                for g in (g_ours, g_pass):
                    rel = ((g - direct).abs().max() / direct.abs().max()).item()
                    g1_worst = max(g1_worst, rel)
                # G2: per trial and per point against saved Fig. 2 learned errors.
                err = sq_error(direct, truth).numpy()
                ref_err = saved["squared_error"][i, j, k].reshape(-1)
                trial_db = np.abs(10 * np.log10(err / ref_err)).max()
                point_db = abs(fig2_stat(err, en) - fig2_stat(ref_err, en))
                g2_trial_worst = max(g2_trial_worst, trial_db)
                g2_point_worst = max(g2_point_worst, point_db)
                # G3a: c = 1e-8 vs forced beta = 0 (relaxed EM at every stage).
                tiny = torch.full((len(obs), 3), 1e-8, dtype=torch.float64)
                g_small = run(model, ctx, c=tiny)
                g_em = run(model, ctx, beta_zero=True)
                g_em_direct = model(*obs.args(), gate_override=0.0)
                rel_a = ((g_small - g_em).abs().max() / g_em.abs().max()).item()
                rel_a2 = ((g_em - g_em_direct).abs().max() / g_em.abs().max()).item()
                g3a_worst = max(g3a_worst, rel_a, rel_a2)
                # G3b: very large c, filtered branch -> 0, stage = (1 - beta) * dc.
                if k == 0:
                    big = torch.full((len(obs), 3), 1e8, dtype=torch.float64)
                    g = ctx.g0
                    g1, info = stage(model, ctx, 0, g, c=big, want=True)
                    hs, _ = smooth_shrink(hankel(info["dc"].mT), big)
                    filt = unhankel(hs).mT
                    expected = info["dc"] * (1 - info["beta"])[:, None, :]
                    g_big = run(model, ctx, c=big)
                    g3b[f"{ref}/{snr:g}"] = dict(
                        filtered_over_dc=(filt.norm() / info["dc"].norm()).item(),
                        stage0_vs_one_minus_beta_dc=((g1 - expected).abs().max() / expected.abs().max()).item(),
                        beta_stage0_median=float(info["beta"].median()),
                        nmse_db_big_c=float(fig2_stat(sq_error(g_big, truth).numpy(), en)),
                        nmse_db_beta0=float(fig2_stat(sq_error(g_em, truth).numpy(), en)),
                        nmse_db_learned=float(fig2_stat(err, en)),
                    )
            print(f"ref {ref} snr {snr:g} done  {time.perf_counter() - t0:.1f}s", flush=True)
    report["G1"] = dict(max_rel=g1_worst, threshold=1e-12, passed=g1_worst < 1e-12)
    report["G2"] = dict(max_point_db=g2_point_worst, max_trial_db=g2_trial_worst,
                        threshold_db=0.02, passed=g2_point_worst <= 0.02 and g2_trial_worst <= 0.02)
    report["G3"] = dict(a_max_rel=g3a_worst, a_threshold=1e-10, a_passed=g3a_worst < 1e-10,
                        b_large_c_1e8=g3b)
    report["runtime_s"] = time.perf_counter() - t0
    (OUT / "gates.json").write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "G3"}, indent=2, default=lambda o: o.item()))
    print("G3a", report["G3"]["a_max_rel"], report["G3"]["a_passed"])


if __name__ == "__main__":
    main()
