"""Replot the retained, verified presentation data; no estimator is run."""
from pathlib import Path
import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/rydberg-final-slides-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

OUT = Path(__file__).resolve().parent
DATA = json.loads((OUT / "final_results_data.json").read_text())
COLORS = {
    "receiver_mean": "#123A63", "compact_sparse": "#009E73",
    "hs1": "#7B3294", "em100": "#686D76",
    "gdap": "#D55E00", "fast_gdap": "#2999C9",
}
LABELS = {
    "receiver_mean": "Learned receiver", "compact_sparse": "Sparse + EM",
    "hs1": "HS-GS (1 sweep)", "em100": "EM-GS",
    "gdap": "GDAP (adapted)", "fast_gdap": "Fast GDAP (adapted)",
}
MARKERS = dict(zip(COLORS, ["*", "P", "o", "s", "^", "D"]))
LINES = dict(zip(COLORS, ["-", "--", "-", ":", "--", "-."]))
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 16,
    "axes.titlesize": 18, "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#6B7280", "text.color": "#18212B",
    "axes.labelcolor": "#18212B", "pdf.fonttype": 42, "svg.fonttype": "none",
})


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / (name+"."+ext), dpi=200, facecolor="white")
    plt.close(fig)


def main_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    snrs = [-10, -5, 0, 5, 10, 15]
    for ax, rsr in zip(axes, [5, 12, 20]):
        ax.axvspan(-10, 0, color="#F0F2F5", zorder=0)
        for method in COLORS:
            values = [next(r["nmse_db"] for r in DATA["main_curves"]
                           if r["method"] == method and r["snr_db"] == snr
                           and r["reference_db"] == rsr) for snr in snrs]
            ax.plot(snrs, values, color=COLORS[method], marker=MARKERS[method],
                    ls=LINES[method], lw=2.7 if method=="receiver_mean" else 1.8,
                    ms=8 if method=="receiver_mean" else 5,
                    mfc=COLORS[method] if method=="receiver_mean" else "white",
                    mew=1.1, label=LABELS[method], clip_on=False)
        ax.set(xlim=(-10,15), ylim=(-30,11), xticks=snrs,
               yticks=[-30,-20,-10,0,10], xlabel="SNR (dB)")
        ax.set_title(f"Reference = {rsr} dB", pad=10)
        ax.grid(alpha=.3, lw=.7)
    axes[0].set_ylabel("NMSE (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,1.01), ncol=3, frameon=False,
               fontsize=13, handlelength=2.6, columnspacing=1.8)
    fig.subplots_adjust(left=.075, right=.985, bottom=.16, top=.73, wspace=.14)
    save(fig, "final_results_main_nmse")


def subgroups():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    regimes = ["L2", "L4", "random3to7"]
    refs = [5, 12, 20]
    norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
    for ax, snr in zip(axes, [0, 15]):
        a = np.array([[next(r["gain_db"] for r in DATA["subgroups"]
                           if r["regime"]==reg and r["reference_db"]==rsr
                           and r["snr_db"]==snr) for rsr in refs] for reg in regimes])
        im=ax.imshow(a,cmap="PuOr_r",norm=norm,aspect="auto")
        ax.set_xticks(range(3), [str(x) for x in refs])
        ax.set_yticks(range(3), ["2 paths", "4 paths", "Random 3–7"])
        ax.set_xlabel("Reference strength (dB)")
        ax.set_title(f"SNR = {snr} dB",pad=12)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f"{a[i,j]:+.2f}",ha="center",va="center",
                        fontsize=21,color="white" if a[i,j]<-.9 or a[i,j]>1.4 else "#17202A")
        ax.tick_params(length=0,pad=9)
        ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=.145,right=.88,bottom=.27,top=.85,wspace=.49)
    cax=fig.add_axes([.91,.28,.018,.55])
    cb=fig.colorbar(im,cax=cax,ticks=[-2,0,2])
    cb.ax.set_ylabel("NMSE gain (dB)",fontsize=14)
    fig.text(.5,.055,"HS-GS NMSE − learned NMSE: positive favours learned; negative favours HS-GS.",
             ha="center",fontsize=13)
    save(fig,"final_results_subgroups")


def grid_shift():
    fig,axes=plt.subplots(1,2,figsize=(12,4.25))
    offsets=[0,.25,.5]
    for ax,snr in zip(axes,[0,15]):
        for method in ["receiver_mean","hs1","compact_sparse"]:
            values=[next(r["nmse_db"] for r in DATA["mismatch_rows"]
                         if r["snr_db"]==snr and r["method"]==method
                         and r["offset_bins"]==delta) for delta in offsets]
            ax.plot(offsets,values,color=COLORS[method],marker=MARKERS[method],
                    ls=LINES[method],lw=2.5,ms=8,label=LABELS[method])
        ax.set_title(f"SNR = {snr} dB",pad=12)
        ax.set_xticks(offsets,["0","¼","½"])
        ax.set_xlabel("Sparse dictionary shift (bins)")
        ax.set_ylabel("NMSE (dB)")
        ax.set_xlim(-.025,.525)
        ax.grid(alpha=.3,lw=.7)
    axes[0].set_ylim(-10.7,-8.45)
    axes[1].set_ylim(-26.5,-21.8)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.5,1.02),ncol=3,frameon=False,fontsize=14)
    fig.subplots_adjust(left=.085,right=.985,bottom=.18,top=.75,wspace=.27)
    save(fig,"final_results_grid_shift")

def full_range():
    fig, axes = plt.subplots(1,3,figsize=(12,4.4),sharey=True)
    snrs = sorted({r["snr_db"] for r in DATA["fullrange_curves"]})
    for ax,rsr in zip(axes,[5,12,20]):
        for method in COLORS:
            values=[next(r["nmse_db"] for r in DATA["fullrange_curves"]
                         if r["method"]==method and r["reference_db"]==rsr
                         and r["snr_db"]==snr) for snr in snrs]
            ax.plot(snrs,values,color=COLORS[method],marker=MARKERS[method],
                    ls=LINES[method],lw=2.5 if method=="receiver_mean" else 1.6,
                    ms=5 if method=="receiver_mean" else 3,
                    mfc=COLORS[method] if method=="receiver_mean" else "white",
                    label=LABELS[method],clip_on=False)
        ax.set(xlim=(0,60),xticks=[0,20,40,60],ylim=(-80,5),
               yticks=[-80,-60,-40,-20,0],xlabel="SNR (dB)")
        ax.set_title(f"Reference = {rsr} dB",pad=10)
        ax.grid(alpha=.3,lw=.7)
    axes[0].set_ylabel("NMSE (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.5,1.01),ncol=3,frameon=False,
               fontsize=13,handlelength=2.6,columnspacing=1.8)
    fig.subplots_adjust(left=.075,right=.985,bottom=.16,top=.73,wspace=.14)
    save(fig,"final_results_fullrange")


if __name__=="__main__":
    main_comparison()
    subgroups()
    grid_shift()
    full_range()
