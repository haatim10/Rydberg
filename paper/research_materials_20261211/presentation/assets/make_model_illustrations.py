"""Analytic teaching illustrations, not receiver-performance experiments."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import i0e

OUT = Path(__file__).resolve().parent
BLUE = "#3434b8"
TEAL = "#16877b"
ORANGE = "#cc7832"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.labelsize": 15,
    "legend.fontsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": .18,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "lines.linewidth": 2.2,
})

def finish(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.07)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=.07)
    plt.close(fig)

# Two chosen continuous-angle paths; the real components add exactly.
n = np.arange(32)
theta = np.deg2rad([-8., 14.])
alpha = np.array([.8 + 0j, .5 * np.exp(.6j)])
components = alpha[:, None] * np.exp(-1j * np.pi * np.sin(theta)[:, None] * n)
total = components.sum(axis=0)
fig, ax = plt.subplots(figsize=(5.5, 3.75), layout="constrained")
ax.plot(n, components[0].real, color=TEAL, alpha=.85, label="Path 1")
ax.plot(n, components[1].real, color=ORANGE, alpha=.85, label="Path 2")
ax.plot(n, total.real, color=BLUE, linewidth=2.7, label="Their sum")
ax.set(xlabel="Array element index $n$", ylabel="Real channel component",
       xlim=(0, 31), xticks=[0, 8, 16, 24, 31])
ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=10.5,
          bbox_to_anchor=(.5, 1.18), handlelength=1.4, columnspacing=1.0)
finish(fig, "multipath_components")
np.savetxt(OUT / "multipath_components.csv",
           np.column_stack([n, components.real.T, total.real]),
           delimiter=",", header="element,path1_real,path2_real,sum_real", comments="")

# Noiseless signal and reference both have unit amplitude.
degrees = np.linspace(-180., 180., 721)
u = np.exp(1j * np.deg2rad(degrees))
z_with = np.abs(u + 1.)
z_without = np.abs(u)
fig, ax = plt.subplots(figsize=(5.5, 3.75), layout="constrained")
ax.plot(degrees, z_with, color=BLUE, label="With reference")
ax.plot(degrees, z_without, color=TEAL, linestyle="--", label="Without reference")
ax.set(xlabel=r"Relative phase $\phi$ (degrees)", ylabel="Measured magnitude",
       xlim=(-180, 180), ylim=(-.05, 2.16),
       xticks=[-180, -90, 0, 90, 180], yticks=[0, 1, 2])
ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=11,
          bbox_to_anchor=(.5, 1.18), handlelength=1.5, columnspacing=1.0)
finish(fig, "reference_interference")
np.savetxt(OUT / "reference_interference.csv",
           np.column_stack([degrees, z_with, z_without]),
           delimiter=",", header="phase_degrees,with_reference,without_reference", comments="")

# Exact conditional Rician densities for complex-noise variance v.
z = np.linspace(0., 8., 2401)
nu = 1.
variances = [.1, 1., 3.]
densities = []
integrals = []
fig, ax = plt.subplots(figsize=(5.5, 3.75), layout="constrained")
for v, color in zip(variances, [BLUE, TEAL, ORANGE]):
    kappa = 2. * z * nu / v
    density = (2. * z / v) * np.exp(-(z - nu) ** 2 / v) * i0e(kappa)
    densities.append(density)
    integrals.append(float(np.trapezoid(density, z)))
    ax.plot(z, density, color=color, label=f"$v={v:g}$")
ax.axvline(nu, color="#666666", linestyle=":", linewidth=1.1)
ax.set(xlabel="Measured magnitude $z$", ylabel="Probability density",
       xlim=(0., 5.), ylim=(0., 1.95))
ax.legend(loc="upper center", ncol=3, frameon=False,
          bbox_to_anchor=(.5, 1.18), handlelength=1.4, columnspacing=1.0)
finish(fig, "rician_observations")
np.savetxt(OUT / "rician_observations.csv",
           np.column_stack([z, *densities]), delimiter=",",
           header="magnitude,density_v0.1,density_v1,density_v3", comments="")

assert np.allclose(z_without, 1.)
assert np.isclose(z_with[360], 2.) and np.isclose(z_with[0], 0., atol=1e-12)
assert all(abs(x - 1.) < 1e-5 for x in integrals), integrals
(OUT / "illustration_metadata.json").write_text(json.dumps({
    "purpose": "Analytic teaching illustrations, not receiver-performance experiments",
    "multipath": {"N": 32, "angles_degrees": [-8, 14],
                  "gains": [[float(a.real), float(a.imag)] for a in alpha]},
    "reference": {"signal_amplitude": 1, "reference_amplitude": 1, "noise": 0},
    "rician": {"noiseless_magnitude": nu, "complex_noise_variances": variances,
               "density_integrals_0_to_8": integrals},
}, indent=2) + "\n")
print("Created three analytic vector illustrations.")
