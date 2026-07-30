#!/usr/bin/env python3
"""Graphical abstract: Robust EEG-fNIRS Emotion Recognition.

Matplotlib re-draw in the style of the original graphical abstract
(rounded cards, flat icons, soft palette).
Changes vs. v1: fusion shown as concat "[;]" (was a plus sign),
"(optional gating)" note inside the two-tower box,
key-result banner updated to early fusion 0.320.

Output: figures/graphical_abstract.png (1200 x 1200)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon

OUT = Path(__file__).resolve().parents[1] / "figures" / "graphical_abstract.png"

BLUE_EC, BLUE_FC = "#2f6fb2", "#eaf1fa"
ORANGE_EC, ORANGE_FC = "#d9822b", "#fdf2e4"
GREEN_EC, GREEN_FC = "#3d9e4d", "#eaf6ec"
RED_EC, RED_FC = "#d95f4b", "#fceeea"
YEL_EC, YEL_FC = "#d9a62e", "#fdf6e1"
PURP_EC, PURP_FC = "#7b3ff2", "#f3ebfd"
INK = "#1a2430"
GRAY = "#5a6472"

fig, ax = plt.subplots(figsize=(10, 10), dpi=120)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)


def rbox(x, y, w, h, ec, fc, lw=2.0, ls="-", rounding=1.6, zorder=3):
    b = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={rounding}",
                       linewidth=lw, edgecolor=ec, facecolor=fc,
                       linestyle=ls, zorder=zorder)
    ax.add_patch(b)
    return b


def arrow(x1, y1, x2, y2, color=INK, lw=2.4, ls="-", rad=0.0, ms=20, zorder=2):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                        mutation_scale=ms, linewidth=lw, color=color,
                        linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                        zorder=zorder, shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    return a


# --- small flat icons ------------------------------------------------------------
def icon_head_eeg(cx, cy, s=1.0, color=BLUE_EC):
    ax.add_patch(Circle((cx, cy), 2.6 * s, fill=False, ec=color, lw=1.8, zorder=5))
    t = np.linspace(0, 2 * np.pi, 60)
    ax.plot(cx + 2.6 * s * np.cos(t) * 0.999, cy + 2.6 * s * np.sin(t),
            color=color, lw=0)  # noop keep style
    xs = np.linspace(cx - 1.7 * s, cx + 1.7 * s, 9)
    ys = cy + np.array([0, .8, -.8, .6, -.6, .9, -.9, 0, 0]) * s * 0.9
    ax.plot(xs, ys, color=color, lw=1.6, zorder=6, solid_capstyle="round")


def icon_head_fnirs(cx, cy, s=1.0, color=RED_EC):
    ax.add_patch(Circle((cx, cy), 2.6 * s, fill=False, ec=color, lw=1.8, zorder=5))
    for dx in (-1.5, 0, 1.5):
        ax.add_patch(Circle((cx + dx * s, cy + 1.6 * s), 0.55 * s,
                            fc=color, ec=color, zorder=6))


def icon_video(cx, cy, s=1.0, color=BLUE_EC):
    rbox(cx - 2.4 * s, cy - 1.8 * s, 4.8 * s, 3.6 * s, color, "white",
         lw=1.8, rounding=0.5 * s, zorder=5)
    ax.add_patch(Polygon([(cx - 0.7 * s, cy - 1.0 * s),
                          (cx - 0.7 * s, cy + 1.0 * s),
                          (cx + 1.2 * s, cy)], closed=True,
                         fc=color, ec=color, zorder=6))


def icon_wave(cx, cy, s=1.0, color=ORANGE_EC):
    xs = np.linspace(cx - 3 * s, cx + 3 * s, 200)
    ys = cy + np.exp(-((xs - cx) / (1.3 * s)) ** 2) * 3.2 * s * np.sin((xs - cx) / s * 4.5)
    ax.plot(xs, ys, color=color, lw=1.8, zorder=5, solid_capstyle="round")


def icon_molecule(cx, cy, s=1.0):
    pts = [(cx - 2 * s, cy - 1 * s, RED_EC), (cx + 2 * s, cy - 1.2 * s, BLUE_EC),
           (cx, cy + 1.8 * s, ORANGE_EC), (cx + 0.2 * s, cy - 0.2 * s, GRAY)]
    hub = pts[3]
    for (px, py, c) in pts[:3]:
        ax.plot([hub[0], px], [hub[1], py], color=GRAY, lw=1.4, zorder=5)
    for (px, py, c) in pts:
        ax.add_patch(Circle((px, py), 0.75 * s, fc=c, ec="white", lw=1.0, zorder=6))


def icon_target(cx, cy, s=1.0, color=YEL_EC):
    for r, lw in ((2.6, 1.8), (1.6, 1.6), (0.7, 1.4)):
        ax.add_patch(Circle((cx, cy), r * s, fill=False, ec=color, lw=lw, zorder=5))
    arrow(cx + 1.2 * s, cy + 1.2 * s, cx + 3.4 * s, cy + 3.4 * s,
          color=color, lw=1.8, ms=12, zorder=6)


def icon_trophy(cx, cy, s=1.0, color=PURP_EC):
    cup = Polygon([(cx - 2.2 * s, cy + 2.6 * s), (cx + 2.2 * s, cy + 2.6 * s),
                   (cx + 1.2 * s, cy + 0.2 * s), (cx - 1.2 * s, cy + 0.2 * s)],
                  closed=True, fc=color, ec=color, zorder=5)
    ax.add_patch(cup)
    ax.plot([cx, cx], [cy + 0.2 * s, cy - 1.2 * s], color=color, lw=2.4 * s, zorder=5)
    ax.plot([cx - 1.4 * s, cx + 1.4 * s], [cy - 1.2 * s, cy - 1.2 * s],
            color=color, lw=2.4 * s, zorder=5, solid_capstyle="round")
    ax.plot([cx - 2.2 * s, cx - 3.2 * s, cx - 1.6 * s],
            [cy + 2.4 * s, cy + 1.4 * s, cy + 1.2 * s], color=color, lw=1.6, zorder=5)
    ax.plot([cx + 2.2 * s, cx + 3.2 * s, cx + 1.6 * s],
            [cy + 2.4 * s, cy + 1.4 * s, cy + 1.2 * s], color=color, lw=1.6, zorder=5)


# --- title -----------------------------------------------------------------------
ax.text(50, 96, "Robust EEG-fNIRS Emotion Recognition",
        ha="center", va="center", fontsize=22, weight="bold", color=INK)
ax.text(50, 91.8,
        "Train-time modality dropout enables zero-mask inference when one modality is missing",
        ha="center", va="center", fontsize=11.5, color=GRAY)

# --- Input card --------------------------------------------------------------------
rbox(5, 70, 33, 17, BLUE_EC, BLUE_FC)
ax.text(21.5, 84, "Input", ha="center", fontsize=14, weight="bold", color=BLUE_EC)
icon_head_eeg(10, 79.5, 0.85)
ax.text(15, 79.5, "64-ch EEG", ha="left", va="center", fontsize=11.5, color=INK)
icon_head_fnirs(10, 75.5, 0.85)
ax.text(15, 75.5, "51-ch fNIRS", ha="left", va="center", fontsize=11.5, color=INK)
icon_video(10, 72, 0.75)
ax.text(15, 72, "Video + labels", ha="left", va="center", fontsize=11.5, color=INK)

# --- Preprocess card -----------------------------------------------------------------
rbox(60, 70, 35, 17, ORANGE_EC, ORANGE_FC)
ax.text(77.5, 84, "Preprocess", ha="center", fontsize=14, weight="bold", color=ORANGE_EC)
icon_wave(66.5, 78.5, 0.8)
ax.text(71, 78.5, "Band-power features", ha="left", va="center", fontsize=11.5, color=INK)
icon_molecule(66.5, 73.5, 0.8)
ax.text(71, 73.5, "HbO / HbR / HbT stats", ha="left", va="center", fontsize=11.5, color=INK)

arrow(38.5, 78.5, 59.5, 78.5, color=GRAY, lw=2.6)

# --- dropout dashed arrow + note ------------------------------------------------------
arrow(66, 69.6, 55, 62.6, color=GREEN_EC, lw=2.0, ls=(0, (4, 3)), rad=0.3, ms=16)
ax.text(33, 66.8, "dropout masks $m_e, m_f$", ha="center", va="center",
        fontsize=10.5, color=GREEN_EC, style="italic")
rbox(66, 63.8, 31, 5.6, GREEN_EC, "#f2faf3", lw=1.6, rounding=1.0)
ax.text(81.5, 66.6, "During training, EEG or fNIRS\nis randomly masked with $p = 0.2$",
        ha="center", va="center", fontsize=9, color=INK, linespacing=1.4)

# --- Two-tower MLP box ------------------------------------------------------------------
rbox(10, 24, 80, 38, GREEN_EC, "#eef8ef", lw=2.2, zorder=1)
ax.text(50, 59.2, "Two-tower MLP", ha="center", fontsize=15.5, weight="bold",
        color="#2b7a38")
ax.text(50, 55.9, "Modality-specific encoders + train-time dropout ($p = 0.2$)   (optional gating)",
        ha="center", fontsize=10, color=INK)

# EEG tower
ax.text(31, 51.8, "EEG tower", ha="center", fontsize=11.5, weight="bold", color=BLUE_EC)
icon_head_eeg(19.8, 52.0, 0.7)
for yy in (46.4, 40.9, 34.0):
    rbox(21, yy, 20, 4.2, BLUE_EC, "#dce9f7", lw=1.6, rounding=0.8)
    ax.text(31, yy + 2.1, "MLP block", ha="center", va="center", fontsize=10, color=INK)
arrow(31, 46.3, 31, 45.2, lw=1.4, ms=10)
ax.text(31, 39.6, "$\\vdots$", ha="center", va="center", fontsize=11, color=GRAY)

# fNIRS tower
ax.text(69, 51.8, "fNIRS tower", ha="center", fontsize=11.5, weight="bold", color=RED_EC)
icon_head_fnirs(80.2, 52.0, 0.7)
for yy in (46.4, 40.9, 34.0):
    rbox(59, yy, 20, 4.2, RED_EC, "#fadfd8", lw=1.6, rounding=0.8)
    ax.text(69, yy + 2.1, "MLP block", ha="center", va="center", fontsize=10, color=INK)
arrow(69, 46.3, 69, 45.2, lw=1.4, ms=10)
ax.text(69, 39.6, "$\\vdots$", ha="center", va="center", fontsize=11, color=GRAY)

# concat node
cc = Circle((50, 34.5), 2.9, fc="white", ec=INK, lw=1.8, zorder=5)
ax.add_patch(cc)
ax.text(50, 34.5, "[;]", ha="center", va="center", fontsize=11, weight="bold",
        color=INK, zorder=6)
ax.text(50, 38.6, "concat", ha="center", va="center", fontsize=8.5, color=GRAY)
arrow(41.2, 36.2, 47.2, 34.9, color=GRAY, lw=1.5, ls=(0, (4, 3)), rad=-0.25, ms=12)
arrow(58.8, 36.2, 52.8, 34.9, color=GRAY, lw=1.5, ls=(0, (4, 3)), rad=0.25, ms=12)

# Fusion MLP
rbox(36, 25.3, 28, 4.2, GREEN_EC, "#d9efdc", lw=1.6, rounding=0.8)
ax.text(50, 27.4, "Fusion MLP", ha="center", va="center", fontsize=10.5, color=INK)
arrow(50, 31.6, 50, 29.6, lw=1.6, ms=12)

# --- Output card --------------------------------------------------------------------------
arrow(50, 23.8, 50, 20.9, color=GRAY, lw=2.6)
rbox(30, 11.5, 40, 9.2, YEL_EC, YEL_FC)
ax.text(50, 18.4, "Output", ha="center", fontsize=13, weight="bold", color="#a97c14")
icon_target(36.5, 14.7, 0.8)
ax.text(41, 15.5, "Valence / Arousal", ha="left", va="center", fontsize=10.5, color=INK)
ax.text(41, 13.2, "Classification & Regression", ha="left", va="center",
        fontsize=10.5, color=INK)

# --- key-result banner ----------------------------------------------------------------------
arrow(50, 11.3, 50, 8.7, color=GRAY, lw=2.6)
rbox(11, 1.8, 78, 6.6, PURP_EC, PURP_FC, lw=2.2)
icon_trophy(17.5, 5.0, 0.85)
ax.text(54.5, 5.9, "Key result: fNIRS-missing F1 = 0.461",
        ha="center", va="center", fontsize=14, weight="bold", color=PURP_EC)
ax.text(54.5, 3.4, "vs. early fusion 0.320 ($p$ < 0.001)",
        ha="center", va="center", fontsize=13, weight="bold", color=PURP_EC)

fig.savefig(OUT, dpi=120, facecolor="white")
print(f"saved: {OUT}")
