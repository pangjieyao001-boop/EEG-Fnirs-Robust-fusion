#!/usr/bin/env python3
"""Figure 2: Proposed Robust Fusion Model with Modality Dropout (with optional cross-modal gating).

Matplotlib re-draw in the style of the original figure (rounded boxes, soft palette).
Output: figures/figure2_architecture.png  (>=2000 px wide)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parents[1] / "figures" / "figure2_architecture.png"

# --- palette (matched to the original figure) --------------------------------
TEAL_EC, TEAL_FC = "#1f9e8f", "#e9f7f4"      # EEG
RED_EC, RED_FC = "#d95f4b", "#fceeea"        # fNIRS
GREEN_EC, GREEN_FC = "#5e9c4e", "#eef7e7"    # Fusion
YEL_EC, YEL_FC = "#d9a62e", "#fdf6e1"        # Prediction
GRAY_EC, GRAY_FC = "#8a8f98", "#f4f5f7"      # masks / notes
INK = "#1a2430"

FIG_W, FIG_H, DPI = 14.0, 8.2, 200           # -> 2800 x 1640 px

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=DPI)
ax.set_xlim(0, 140)
ax.set_ylim(0, 82)
ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)


def rbox(x, y, w, h, text, ec, fc, fs=13, weight="normal", lw=1.8, ls="-",
         text_color=INK, zorder=3, rounding=1.2):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0,rounding_size={rounding}",
                         linewidth=lw, edgecolor=ec, facecolor=fc,
                         linestyle=ls, zorder=zorder)
    ax.add_patch(box)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=text_color, weight=weight, zorder=zorder + 1,
                linespacing=1.35)
    return box


def arrow(x1, y1, x2, y2, color=INK, lw=2.0, ls="-", rad=0.0, zorder=2):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle="-|>", mutation_scale=16,
                        linewidth=lw, color=color, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
                        shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    return a


# --- title --------------------------------------------------------------------
ax.text(70, 79.2, "Reference Robust Fusion Model with Modality Dropout",
        ha="center", va="center", fontsize=21, weight="bold", color=INK)

# --- left annotation boxes ------------------------------------------------------
rbox(2, 48, 21, 25, "", GRAY_EC, "#ffffff")
ax.text(12.5, 69.6, "Train-time:", ha="center", fontsize=13, weight="bold", color=INK)
ax.text(12.5, 59.5,
        "Randomly set\n$m_e = 0$ or $m_f = 0$\nwith probability\n$p = 0.2$",
        ha="center", va="center", fontsize=12.5, color=INK, linespacing=1.5)

rbox(2, 10, 21, 32, "", GRAY_EC, "#ffffff")
ax.text(12.5, 38.4, "Test-time:", ha="center", fontsize=13, weight="bold", color=INK)
ax.text(12.5, 25.5,
        "missing modality is\nzero-masked; gate falls\nback to pass-through\n($\\alpha = 1$); no retraining\nor imputation",
        ha="center", va="center", fontsize=11, color=INK, linespacing=1.55)

# --- EEG lane (top) --------------------------------------------------------------
EEG_Y = 56          # lane vertical center offset for boxes of height 10
BOX_H = 10
rbox(26, EEG_Y, 14, BOX_H, "Input $x_e$", TEAL_EC, TEAL_FC, fs=13.5)
rbox(64, EEG_Y, 24, BOX_H, "EEG encoder $g_e$\n(2-layer MLP)", TEAL_EC, TEAL_FC, fs=13.5)

# mask circle
mc_e = Circle((49.5, EEG_Y + BOX_H / 2), 2.6, facecolor="white",
              edgecolor=INK, linewidth=1.8, zorder=4)
ax.add_patch(mc_e)
ax.text(49.5, EEG_Y + BOX_H / 2, "$\\odot$", ha="center", va="center",
        fontsize=15, color=INK, zorder=5)
ax.text(56.5, EEG_Y + BOX_H + 2.6, "$m_e \\odot x_e$", ha="center", va="center",
        fontsize=13, color=INK)

rbox(43, EEG_Y + 15, 13, 6, "Mask $m_e$", GRAY_EC, GRAY_FC, fs=11.5)
arrow(49.5, EEG_Y + 15, 49.5, EEG_Y + BOX_H / 2 + 2.6, color=GRAY_EC, lw=1.6, ls=(0, (4, 3)))

arrow(40, EEG_Y + BOX_H / 2, 46.9, EEG_Y + BOX_H / 2)
arrow(52.1, EEG_Y + BOX_H / 2, 64, EEG_Y + BOX_H / 2)

# lane dashed frame (input + mask + encoder)
frame_e = FancyBboxPatch((24, EEG_Y - 3.2), 66, BOX_H + 11.0,
                         boxstyle="round,pad=0,rounding_size=1.6",
                         linewidth=1.5, edgecolor=TEAL_EC, facecolor="none",
                         linestyle=(0, (5, 4)), zorder=1)
ax.add_patch(frame_e)

# --- fNIRS lane (bottom) ---------------------------------------------------------
FNR_Y = 18
rbox(26, FNR_Y, 14, BOX_H, "Input $x_f$", RED_EC, RED_FC, fs=13.5)
rbox(64, FNR_Y, 24, BOX_H, "fNIRS encoder $g_f$\n(2-layer MLP)", RED_EC, RED_FC, fs=13.5)

mc_f = Circle((49.5, FNR_Y + BOX_H / 2), 2.6, facecolor="white",
              edgecolor=INK, linewidth=1.8, zorder=4)
ax.add_patch(mc_f)
ax.text(49.5, FNR_Y + BOX_H / 2, "$\\odot$", ha="center", va="center",
        fontsize=15, color=INK, zorder=5)
ax.text(56.5, FNR_Y + BOX_H + 2.6, "$m_f \\odot x_f$", ha="center", va="center",
        fontsize=13, color=INK)

rbox(43, FNR_Y - 11, 13, 6, "Mask $m_f$", GRAY_EC, GRAY_FC, fs=11.5)
arrow(49.5, FNR_Y - 5, 49.5, FNR_Y + BOX_H / 2 - 2.6, color=GRAY_EC, lw=1.6, ls=(0, (4, 3)))

arrow(40, FNR_Y + BOX_H / 2, 46.9, FNR_Y + BOX_H / 2)
arrow(52.1, FNR_Y + BOX_H / 2, 64, FNR_Y + BOX_H / 2)

frame_f = FancyBboxPatch((24, FNR_Y - 3.2), 66, BOX_H + 11.0,
                         boxstyle="round,pad=0,rounding_size=1.6",
                         linewidth=1.5, edgecolor=RED_EC, facecolor="none",
                         linestyle=(0, (5, 4)), zorder=1)
ax.add_patch(frame_f)

# --- cross-modal gating module (dashed box around the latents) -------------------
G_X, G_Y, G_W, G_H = 94, 12, 30, 60
gate = FancyBboxPatch((G_X, G_Y), G_W, G_H,
                      boxstyle="round,pad=0,rounding_size=1.8",
                      linewidth=1.8, edgecolor="#7b5ea7", facecolor="#f6f2fb",
                      linestyle=(0, (5, 4)), zorder=1)
ax.add_patch(gate)
ax.text(G_X + G_W / 2, G_Y + G_H - 3.4, "Cross-modal gating (optional)",
        ha="center", va="center", fontsize=12.5, weight="bold", color="#5d3f8c")

LAT_W, LAT_H = 13, 8
ze = (G_X + (G_W - LAT_W) / 2, 52)      # latent z_e position
zf = (G_X + (G_W - LAT_W) / 2, 22)      # latent z_f position
rbox(*ze, LAT_W, LAT_H, "Latent $z_e$", TEAL_EC, TEAL_FC, fs=13)
rbox(*zf, LAT_W, LAT_H, "Latent $z_f$", RED_EC, RED_FC, fs=13)

# encoders -> latents
arrow(88, EEG_Y + BOX_H / 2, ze[0], ze[1] + LAT_H / 2)
arrow(88, FNR_Y + BOX_H / 2, zf[0], zf[1] + LAT_H / 2)

# bidirectional gating arrows between z_e and z_f
xc_l = ze[0] + 2.2
xc_r = ze[0] + LAT_W - 2.2
arrow(xc_l, ze[1], xc_l, zf[1] + LAT_H, color="#7b5ea7", lw=1.8, rad=0.35)
arrow(xc_r, zf[1] + LAT_H, xc_r, ze[1], color="#7b5ea7", lw=1.8, rad=0.35)
ax.text(G_X + G_W / 2, 43.5, "$\\alpha_f = \\sigma(W_{e\\to f}\\, z_e)$",
        ha="center", va="center", fontsize=11.5, color="#5d3f8c")
ax.text(G_X + G_W / 2, 39.5, "$\\alpha_e = \\sigma(W_{f\\to e}\\, z_f)$",
        ha="center", va="center", fontsize=11.5, color="#5d3f8c")

# --- fusion stack (right) ----------------------------------------------------------
FUS_X = 128.5
rbox(FUS_X, 52, 11, 12, "Concat\n$[\\tilde{z}_e;\\, \\tilde{z}_f]$",
     GREEN_EC, GREEN_FC, fs=11.5)
rbox(FUS_X, 34, 11, 12, "Classifier $h$\n(2-layer MLP)", GREEN_EC, GREEN_FC, fs=11)
rbox(FUS_X, 16, 11, 10, "Output\n$\\hat{y}$", YEL_EC, YEL_FC, fs=12.5)

# gated latents -> concat (curved)
arrow(ze[0] + LAT_W, ze[1] + LAT_H / 2, FUS_X, 58, rad=-0.18)
arrow(zf[0] + LAT_W, zf[1] + LAT_H / 2, FUS_X, 56, rad=0.22)
ax.text(126.9, 62.5, "$\\tilde{z}_e$", ha="center", fontsize=11.5, color=INK)
ax.text(120.0, 18.8, "$\\tilde{z}_f$", ha="center", fontsize=11.5, color=INK)

arrow(FUS_X + 5.5, 52, FUS_X + 5.5, 46)
arrow(FUS_X + 5.5, 34, FUS_X + 5.5, 26)

# --- legend ------------------------------------------------------------------------
leg_y = 4.5
items = [("EEG", TEAL_EC, TEAL_FC), ("fNIRS", RED_EC, RED_FC),
         ("Fusion", GREEN_EC, GREEN_FC), ("Prediction", YEL_EC, YEL_FC)]
x0 = 38
for i, (name, ec, fc) in enumerate(items):
    bx = x0 + i * 17.5
    sw = FancyBboxPatch((bx, leg_y - 1.4), 4, 4,
                        boxstyle="round,pad=0,rounding_size=0.6",
                        linewidth=1.8, edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(sw)
    ax.text(bx + 5.4, leg_y + 0.6, name, ha="left", va="center",
            fontsize=12.5, color=INK)

fig.savefig(OUT, dpi=DPI, facecolor="white")
print(f"saved: {OUT}")
