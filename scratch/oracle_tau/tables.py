"""Render reports/oracle_tau/tables.md from results.json."""
import json
from core import OUT, REFS, SNRS, LOW_SNRS

r = json.loads((OUT / "results.json").read_text())
T = r["table"]
f = lambda x: f"{x:.2f}"
ci = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
L = []
L.append("## Table 1. Absolute NMSE (dB), Fig. 2 statistic\n")
L.append("All 144 realizations; learned and genie arms average three frozen fits. "
         "Genie arms use the true channel. The last four columns use receiver fit 9101 on the 100-realization O-grad subset.\n")
cols = ["L", "Ofix", "Oreal", "Ouser", "Ostage", "Obest-", "Fp4", "Fhard", "Sparse+EM", "HS-GS", "EM-GS"]
names = ["L", "O-fix†", "O-real†", "O-user†", "O-stage†", "O-best⁻†", "F-p4†", "F-hard†", "Sparse+EM", "HS-GS", "EM-GS"]
sub = ["L (seed0, n=100)", "Ograd (seed0, n=100)", "Obest (seed0, n=100)", "Sparse+EM (n=100)"]
subn = ["L ⁽¹⁰⁰⁾", "O-grad† ⁽¹⁰⁰⁾", "O-best† ⁽¹⁰⁰⁾", "Sparse+EM ⁽¹⁰⁰⁾"]
L.append("| Ref / SNR | " + " | ".join(names + subn) + " |")
L.append("|" + "---|" * (1 + len(names) + len(subn)))
for ref in REFS:
    for snr in SNRS:
        t = T[f"{ref}/{snr:g}"]["nmse_db"]
        row = [f(t[c]) for c in cols] + [f(t[c]) if c in t else "–" for c in sub]
        L.append(f"| {ref} / {snr:g} | " + " | ".join(row) + " |")
L.append("\n† genie (true-channel) arm; diagnostic only. O-best⁻ = per-realization minimum of O-fix, O-real, O-user, O-stage.\n")

L.append("## Table 2. Paired differences, primary population (fit 9101, 100 realizations, SNR ≤ 5 dB)\n")
L.append("Per-trial median of the dB difference, with a 95% stratified bootstrap CI. Positive means the second arm has lower NMSE.\n")
keys = ["primary: L - Obest", "primary: Obest - Sparse", "primary: L - Sparse", "primary: L - Oreal",
        "primary: Fp4 - Obest", "primary: Fhard - Obest", "primary: Fp4 - Oreal", "primary: Fhard - Oreal"]
heads = ["L − O-best (controller gap)", "O-best − Sparse+EM (filter gap)", "L − Sparse+EM", "L − O-real",
         "F-p4 − O-best", "F-hard − O-best", "F-p4 − O-real", "F-hard − O-real"]
L.append("| Ref / SNR | " + " | ".join(heads) + " |")
L.append("|" + "---|" * (1 + len(heads)))
for ref in REFS:
    for snr in LOW_SNRS:
        p = T[f"{ref}/{snr:g}"]["paired"]
        L.append(f"| {ref} / {snr:g} | " + " | ".join(ci(p[k]) for k in keys) + " |")

L.append("\n## Table 3. Adaptation gains, all fits and realizations\n")
L.append("Per-trial medians use fit-averaged dB values; the Fig. 2 rows use the pooled statistic. "
         "Captured fraction = (O-fix − L)/(O-fix − O-real). It is unstable when O-fix ≈ O-real, and negative when L is worse than the genie-tuned constant.\n")
keys = ["secondary: L - Obest-", "secondary: Obest- - Sparse", "Ofix - Oreal", "Ofix - L",
        "Fig2-stat: Ofix - Oreal", "Fig2-stat: Ofix - L", "captured fraction (Fig2-stat)"]
heads = ["L − O-best⁻", "O-best⁻ − Sparse+EM", "O-fix − O-real (median)", "O-fix − L (median)",
         "O-fix − O-real (Fig. 2)", "O-fix − L (Fig. 2)", "captured fraction (Fig. 2)"]
L.append("| Ref / SNR | " + " | ".join(heads) + " |")
L.append("|" + "---|" * (1 + len(heads)))
for ref in REFS:
    for snr in SNRS:
        p = T[f"{ref}/{snr:g}"]["paired"]
        L.append(f"| {ref} / {snr:g} | " + " | ".join(ci(p[k]) for k in keys) + " |")

L.append("\n## Table 4. Verdicts (decision rule as preregistered)\n")
L.append("| Ref / SNR | Primary (with O-grad) | Secondary (O-best⁻, 3 fits, 144) | Flag |")
L.append("|---|---|---|---|")
for k, v in r["verdicts"].items():
    L.append(f"| {k} | **{v['primary']}** | {v['secondary']} | {v['flag'] or '–'} |")
L.append(f"\nPrimary tally: {r['tally']}. Overall (needs ≥ 5 of 8): **{r['overall']}**.")
(OUT / "tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
