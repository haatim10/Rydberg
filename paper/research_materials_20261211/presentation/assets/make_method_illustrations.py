"""Exact Bessel-ratio illustration for the Rician EM explanation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import i0e, i1e

out = Path(__file__).resolve().parent
kappa = np.linspace(0., 12., 601)
ratio = i1e(kappa) / i0e(kappa)
assert ratio[0] == 0 and np.all(np.diff(ratio) > 0) and np.all(ratio < 1)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15,
    "axes.labelsize": 16, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})
fig, ax = plt.subplots(figsize=(5.0, 3.8), layout="constrained")
ax.plot(kappa, ratio, color="#3434b8", linewidth=2.8)
ax.axhline(1, color="#777777", linestyle="--", linewidth=1.3)
ax.set(xlabel=r"Concentration $\kappa$", ylabel=r"$I_1(\kappa)/I_0(\kappa)$",
       xlim=(0, 12), ylim=(0, 1.05), xticks=[0, 4, 8, 12], yticks=[0, .5, 1])
ax.grid(alpha=.18)
fig.savefig(out/"bessel_ratio.pdf", bbox_inches="tight", pad_inches=.08)
fig.savefig(out/"bessel_ratio.svg", bbox_inches="tight", pad_inches=.08)
plt.close(fig)
np.savetxt(out/"bessel_ratio.csv", np.column_stack([kappa,ratio]),
           delimiter=",", header="kappa,bessel_ratio", comments="")
print("Created exact Bessel-ratio illustration.")
