"""Plot channel NMSE against array size and user count on the same grid."""

import argparse
import csv

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from study import (ARCHIVE, DRAWS, ELEMENTS, FITS, METHODS, OUT, PATH_REGIMES,
                   PILOTS, REFERENCES, SNRS, USERS, archived_block)


def user_data():
    errors = np.empty((len(REFERENCES), len(PATH_REGIMES), len(USERS), len(SNRS), len(METHODS), DRAWS))
    power = np.empty((len(REFERENCES), len(PATH_REGIMES), len(USERS), DRAWS))
    with (ARCHIVE / "by_setting.csv").open(newline="") as file:
        reference_scores = {
            (int(row["K"]), float(row["rsr_db"]), row["regime"], float(row["snr_db"])):
            (float(row["learned_nmse_db"]), float(row["sparse_nmse_db"]))
            for row in csv.DictReader(file)
        }
    for p, (regime, _) in enumerate(PATH_REGIMES):
        for x, users in enumerate(USERS):
            for r, reference in enumerate(REFERENCES):
                energy_error, channel_power = archived_block(users, reference, regime)
                errors[r, p, x] = energy_error
                power[r, p, x] = channel_power
                score = method_scores(energy_error.sum(-1), channel_power.sum())
                archived = [reference_scores[users, reference, regime, snr] for snr in SNRS]
                np.testing.assert_allclose(score, archived, rtol=1e-13, atol=1e-12)
    return errors, power


def array_data():
    with np.load(OUT / "array_nmse_data.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["elements"], ELEMENTS)
        np.testing.assert_array_equal(data["reference_db"], REFERENCES)
        np.testing.assert_array_equal(data["snr_db"], SNRS)
        np.testing.assert_array_equal(data["methods"], METHODS)
        errors, power = data["errors"], data["power"]
    for r, reference in enumerate(REFERENCES):
        for p, (regime, _) in enumerate(PATH_REGIMES):
            saved_errors, saved_power = archived_block(3, reference, regime)
            np.testing.assert_array_equal(errors[r, p, 0], saved_errors)
            np.testing.assert_array_equal(power[r, p, 0], saved_power)
    return errors, power


def method_scores(error_sum, power_sum):
    db = 10 * np.log10(error_sum / power_sum)
    return np.stack((db[..., :len(FITS)].mean(-1), db[..., -1]), axis=-1)


def summarize(errors, power, *, nested):
    nmse = method_scores(errors.sum(-1), power.sum(-1)[..., None, None]).mean(axis=1)
    lower = np.empty_like(nmse)
    upper = np.empty_like(nmse)
    for r, ref_power in enumerate(power):
        for x in range(power.shape[2]):
            # Share resamples across methods, SNRs, and nested array sizes.
            seed = np.random.SeedSequence([20261212042, r, 0 if nested else x + 1])
            rng = np.random.default_rng(seed)
            counts = rng.multinomial(DRAWS, np.full(DRAWS, 1 / DRAWS), size=(4000, len(PATH_REGIMES)))
            boot_error = np.einsum("psmd,bpd->bpsm", errors[r, :, x], counts, optimize=True)
            boot_power = np.einsum("pd,bpd->bp", ref_power[:, x], counts, optimize=True)
            scores = method_scores(boot_error, boot_power[..., None, None]).mean(axis=1)
            lower[r, x], upper[r, x] = np.quantile(scores, (0.025, 0.975), axis=0)
    assert np.isfinite(nmse).all() and np.isfinite(lower).all() and np.isfinite(upper).all()
    assert (lower <= upper).all()
    return nmse, lower, upper


def draw_figure(name, sizes, title, x_label, setup, nmse, lower, upper):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#818C9A",
        "text.color": "#172633", "xtick.color": "#405365", "ytick.color": "#405365",
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 3, figsize=(10.7, 6.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.107, right=0.975, top=0.755, bottom=0.162, hspace=0.45, wspace=0.19)
    fig.text(0.107, 0.936, title, fontsize=21, weight="bold")
    fig.text(0.107, 0.888, setup, fontsize=10.5, color="#405365")
    styles = (("Learned receiver", "#145A7C", "o", "-"), ("Sparse + EM", "#A64D1F", "s", "--"))
    handles = []
    x_positions = np.asarray(sizes) if name == "users" else np.log2(sizes)
    x_margin = 0.07 * (x_positions[-1] - x_positions[0])
    for r, reference in enumerate(REFERENCES):
        for s, snr in enumerate(SNRS):
            ax = axes[r, s]
            ax.set_title(f"SNR {snr:g} dB · Ref. {reference:g} dB".replace("-", "−"), fontsize=11.5,
                         weight="bold", pad=9)
            for m, (label, color, marker, linestyle) in enumerate(styles):
                ax.fill_between(x_positions, lower[r, :, s, m], upper[r, :, s, m],
                                color=color, alpha=0.18, linewidth=0)
                (line,) = ax.plot(x_positions, nmse[r, :, s, m], color=color, marker=marker,
                                  linestyle=linestyle, label=label, linewidth=1.8, markersize=5,
                                  markerfacecolor="white")
                if r == s == 0:
                    handles.append(line)
            ax.grid(True, axis="y", color="#DCE6EC", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_xticks(x_positions, labels=sizes)
            ax.set_xlim(x_positions[0] - x_margin, x_positions[-1] + x_margin)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if s == 0:
                ax.set_ylabel("NMSE (dB)")
    fig.supxlabel(x_label, x=0.54, y=0.095, fontsize=11.5)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.100, 0.831), ncol=2,
               frameon=False)
    fig.text(0.107, 0.045, "Shading shows pointwise 95% bootstrap intervals. Both methods keep their settings across sizes.",
             color="#405365", fontsize=9.1)
    fig.text(0.107, 0.019, "Learned scores average three frozen fits. Each point balances 2, 4, and random 3–7 paths.",
             color="#405365", fontsize=9.1)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"nmse_vs_{name}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=("users", "elements"))
    target = parser.parse_args().target
    cases = DRAWS * len(PATH_REGIMES)
    if target == "users":
        errors, power = user_data()
        arguments = (USERS, "Channel NMSE vs. number of users", "Number of users",
                     f"32 receiver elements · {PILOTS} pilots · {cases} saved cases per point")
    else:
        errors, power = array_data()
        arguments = (ELEMENTS, "Channel NMSE vs. receiver array size", "Number of receiver elements",
                     f"3 users · {PILOTS} pilots · {cases} matched cases per point")
    results = summarize(errors, power, nested=target == "elements")
    draw_figure(target, *arguments, *results)
    print(f"Plotted {results[0].size} checked NMSE values for {target}.")


if __name__ == "__main__":
    main()
