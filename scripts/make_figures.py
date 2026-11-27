"""Redraw the four bar/line charts of the TerraFM flood-mapping repo from its result CSVs.

Fixes overlapping axis labels and uses a validated categorical palette
(blue / orange / aqua: CVD-separable, normal-vision separable). Numbers are read
straight from results/summary.csv and results/kurosiwo_summary.csv.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RES, FIG = REPO / "results", REPO / "figures"

S1, S2, S3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def grouped_bars(ax, labels, series, ylabel, ylim=(0, 100)):
    """series: list of (name, colour, means, stds)."""
    n, k = len(labels), len(series)
    width = 0.8 / k
    x = np.arange(n)
    for i, (name, col, m, s) in enumerate(series):
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, m, width - 0.03, color=col, label=name, zorder=2, edgecolor="white", linewidth=1)
        if s is not None:
            ax.errorbar(pos, m, yerr=s, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=3)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=k, fontsize=9, handlelength=1.2,
              borderaxespad=0.2)


s = pd.read_csv(RES / "summary.csv")
pct = lambda v: 100 * v


def get(cfg, split, cond="full", frac=1.0, metric="water_iou"):
    row = s[(s.config == cfg) & (s.split == split) & (s.condition == cond)
            & (np.isclose(s.label_fraction, frac))]
    assert len(row) == 1, (cfg, split, cond, frac)
    return pct(row[f"{metric}_mean"].iloc[0]), pct(row[f"{metric}_std"].iloc[0])


# ---------- Figure 1: main comparison ----------
cfgs = [("unet_s1", "U-Net\nS1"), ("unet_s2", "U-Net\nS2"), ("unet_s1s2", "U-Net\nS1+S2"),
        ("terrafm_frozen_s1", "TerraFM frozen\nS1"), ("terrafm_frozen_s2", "TerraFM frozen\nS2"),
        ("terrafm_frozen_s1s2", "TerraFM frozen\nS1+S2"),
        ("terrafm_frozen_s1s2_moddrop", "TerraFM frozen\nS1+S2, mod.\ndropout"),
        ("terrafm_finetune_s1s2", "TerraFM\nfine-tuned\nS1+S2")]
test = [get(c, "test") for c, _ in cfgs]
bol = [get(c, "bolivia") for c, _ in cfgs]
fig, ax = plt.subplots(figsize=(10, 4.2))
grouped_bars(ax, [l for _, l in cfgs],
             [("Test split", S1, [m for m, _ in test], [d for _, d in test]),
              ("Bolivia (held-out country)", S2, [m for m, _ in bol], [d for _, d in bol])],
             "Water IoU (%)")
ax.tick_params(axis="x", labelsize=8)
ax.set_title("Flood-water segmentation on Sen1Floods11 (mean ± s.d., 3 seeds)", pad=28)
fig.savefig(FIG / "fig1_main_comparison.png")
plt.close(fig)

# ---------- Figure 2: missing optical ----------
cfgs2 = [("unet_s1s2", "U-Net\nS1+S2"), ("terrafm_frozen_s1s2", "TerraFM frozen\nS1+S2"),
         ("terrafm_frozen_s1s2_moddrop", "TerraFM frozen\nS1+S2, modality\ndropout"),
         ("terrafm_finetune_s1s2", "TerraFM fine-tuned\nS1+S2")]
ser = []
for cond, name, col in [("full", "Optical available", S1), ("clouds50", "50% cloud cover", S2),
                        ("no_s2", "No optical image", S3)]:
    v = [get(c, "test", cond) for c, _ in cfgs2]
    ser.append((name, col, [m for m, _ in v], [d for _, d in v]))
fig, ax = plt.subplots(figsize=(8, 4.2))
grouped_bars(ax, [l for _, l in cfgs2], ser, "Test water IoU (%)")
ax.set_title("What happens when the optical image is lost to cloud", pad=28)
fig.savefig(FIG / "fig2_missing_optical.png")
plt.close(fig)

# ---------- Figure 3: label efficiency ----------
fracs = [0.1, 0.25, 0.5, 1.0]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for cfg, name, col, mk in [("terrafm_frozen_s1s2", "TerraFM frozen, S1+S2", S1, "o"),
                           ("unet_s1s2", "U-Net (scratch), S1+S2", S2, "s")]:
    v = [get(cfg, "test", "full", f) for f in fracs]
    m, d = np.array([a for a, _ in v]), np.array([b for _, b in v])
    ax.plot(fracs, m, color=col, linewidth=2, marker=mk, markersize=7, label=name, zorder=3,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.fill_between(fracs, m - d, m + d, color=col, alpha=0.15, linewidth=0, zorder=2)
ax.set_xscale("log")
ax.set_xticks(fracs, ["10%", "25%", "50%", "100%"])
ax.minorticks_off()
ax.set_xlabel("Share of training chips with labels")
ax.set_ylabel("Test water IoU (%)")
ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("Label efficiency (band = ± s.d., 3 seeds)")
fig.savefig(FIG / "fig3_label_efficiency.png")
plt.close(fig)

# ---------- Kuro Siwo comparison ----------
k = pd.read_csv(RES / "kurosiwo_summary.csv")
k = k[k.split == "test"].set_index("config")
kc = [("unet_post", "U-Net\nflood only"), ("unet_prepost", "U-Net\nbefore + flood"),
      ("terrafm_frozen_post", "TerraFM frozen\nflood only"),
      ("terrafm_frozen_diff", "TerraFM frozen\nbefore + flood\ndifference"),
      ("terrafm_frozen_concat", "TerraFM frozen\nbefore + flood\ndiff. + both"),
      ("terrafm_frozen_concat_2pre", "TerraFM frozen\n2 before + flood\ndiff. + both"),
      ("terrafm_finetune_concat", "TerraFM fine-tuned\nbefore + flood\ndiff. + both (1 seed)")]
ser = []
for met, name, col in [("iou_flood", "Flood IoU", S1), ("iou_permanent", "Permanent-water IoU", S2),
                       ("miou", "mIoU (3 classes)", S3)]:
    m = [pct(k.loc[c, f"{met}_mean"]) for c, _ in kc]
    d = [pct(k.loc[c, f"{met}_std"]) if not np.isnan(k.loc[c, f"{met}_std"]) else 0 for c, _ in kc]
    ser.append((name, col, m, d))
fig, ax = plt.subplots(figsize=(11, 4.4))
grouped_bars(ax, [l for _, l in kc], ser, "Test score (%)")
ax.tick_params(axis="x", labelsize=8.5)
ax.set_title("Flood change detection on Kuro Siwo (Copernicus-Bench Flood-S1, mean ± s.d.)", pad=28)
fig.savefig(FIG / "kurosiwo_comparison.png")
plt.close(fig)
print("figures written to", FIG)

# ---------- Ditwah: new flood area by method (single series) ----------
d = pd.read_csv(RES / "ditwah_metrics.csv")
d = d.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 3.0))
ax.barh(d["method"], d["new_flood_km2"], height=0.6, color=S1, zorder=2)
for y, (v, iou) in enumerate(zip(d["new_flood_km2"], d["vs_reference_iou"])):
    ax.text(v + 1.5, y, f"{v:.0f} km²  (IoU {iou:.2f})", va="center", fontsize=9, color=INK)
ax.set_xlabel("New flood water in the analysed area (km²)")
ax.set_xlim(0, d["new_flood_km2"].max() * 1.35)
ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
ax.tick_params(axis="y", length=0)
ax.set_title("Cyclone Ditwah: new flood water by method (IoU vs UNOSAT)")
fig.savefig(FIG / "ditwah_area_by_method.png")
plt.close(fig)
print("ditwah area figure written")
