#!/usr/bin/env python3
"""Generate a portrait graphical abstract for the paper."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def draw_rounded_box(ax, x, y, width, height, color, text, fontsize=12, text_color="black"):
    box = mpatches.FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.015",
        facecolor=color, edgecolor="black", linewidth=1.5,
        transform=ax.transData,
    )
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text,
            ha="center", va="center", fontsize=fontsize,
            color=text_color, weight="bold", wrap=True)


def draw_arrow(ax, x1, y1, x2, y2, color="black"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=2))


def main() -> int:
    output_path = Path("figures/graphical_abstract.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Portrait canvas: narrower width makes text appear larger after scaling
    # to column width in LaTeX.
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Title
    ax.text(4, 9.45, "Robust EEG-fNIRS Emotion Recognition",
            ha="center", va="top", fontsize=24, weight="bold", color="#1a1a1a")
    ax.text(4, 8.95, "Train-time modality dropout enables zero-mask inference",
            ha="center", va="top", fontsize=15, color="#444444")

    # Top row: Input -> Preprocess
    draw_rounded_box(ax, 0.6, 6.9, 2.6, 1.5, "#e8f4f8",
                     "Input\n64-ch EEG\n51-ch fNIRS\nVideo + labels", fontsize=14)
    draw_arrow(ax, 3.2, 7.65, 3.8, 7.65)
    draw_rounded_box(ax, 3.8, 6.9, 2.6, 1.5, "#fff4e6",
                     "Preprocess\nBand-power /\nHbO-HbR stats", fontsize=13)

    # Down arrow to model
    draw_arrow(ax, 5.1, 6.9, 5.1, 6.3)

    # Model core
    draw_rounded_box(ax, 1.8, 4.2, 4.4, 2.3, "#e8f5e9",
                     "Two-tower MLP\nModality dropout  $p=0.2$", fontsize=17)
    ax.text(4, 6.65, "dropout masks $m_e, m_f$", ha="center", va="bottom", fontsize=12, color="#2e7d32")

    # Down arrow to output
    draw_arrow(ax, 4, 4.2, 4, 3.6)

    # Output
    draw_rounded_box(ax, 1.8, 2.0, 4.4, 1.5, "#fff9c4",
                     "Output\nValence / Arousal\nClassification & Regression", fontsize=15)

    # Key finding banner - spans full width, large text
    banner = mpatches.FancyBboxPatch(
        (0.1, 0.15), 7.8, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor="#f3e5f5", edgecolor="#7b1fa2", linewidth=2.5,
    )
    ax.add_patch(banner)
    ax.text(4, 0.9,
            "Key result: fNIRS-missing F1 = 0.461\n"
            "vs. early fusion 0.309 ($p < 0.001$)",
            ha="center", va="center", fontsize=18, weight="bold", color="#4a148c")

    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"Saved {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
