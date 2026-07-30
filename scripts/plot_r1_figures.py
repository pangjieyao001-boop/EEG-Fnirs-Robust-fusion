#!/usr/bin/env python3
"""Round-2 figures: deep (Transformer) baselines.

- figures/figure9_deep_baseline.pdf  (new)
    (a) grouped bars: 4 models x 3 structured-missing scenarios (Macro F1)
    (b) "design map" scatter: both_available vs fnirs_missing Macro F1 for
        all 10 models + majority-class baseline
- figures/figure3_cls_robustness.pdf (regenerated, panel (a) now also shows
    the two Transformer baselines; panel (b) unchanged)

Style and helpers are imported from plot_v2_figures.py (Okabe-Ito palette,
sans-serif fonts, Agg backend, error bars = sample std across 32 folds,
np.std(ddof=1)). Transformer models get two new colors (gray / purple) that
do not clash with the existing 8-color map.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_v2_figures import (
    EXP_DIR, MODEL_COLORS, MODEL_KEYS, MODEL_LABELS, RANDOM_PS, RANDOM_SCNS,
    STRUCT_LABELS, STRUCT_SCNS, ERR_KW, fold_values, mean_std,
    plot_structured_panel, save, FIG_DIR,
)

# --------------------------------------------------------------------------
# Transformer baselines
# --------------------------------------------------------------------------
TRANSF_KEYS = ["transformer", "transformer_md02"]
TRANSF_DIRS = {
    "transformer": "cls_transformer_fusion",
    "transformer_md02": "cls_transformer_fusion_md02",
}
MODEL_LABELS.update({
    "transformer": "Transformer (no dropout)",
    "transformer_md02": "Transformer + dropout",
})
MODEL_COLORS.update({
    "transformer": "#7F7F7F",      # gray — outside the Okabe-Ito 8-color map
    "transformer_md02": "#9467BD", # purple — distinct from gated's #CC79A7
})

ALL_KEYS = MODEL_KEYS + TRANSF_KEYS
FIG9_MODELS = ["early_fusion", "transformer", "transformer_md02", "robust_fusion"]


def load_by_dir(dirname: str) -> dict:
    with open(EXP_DIR / dirname / "summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_all() -> dict[str, dict]:
    data = {}
    for k in MODEL_KEYS:
        suffix = "" if k == "robust_fusion_concat" else "_v2"
        data[k] = load_by_dir(f"cls_{k}{suffix}")
    for k in TRANSF_KEYS:
        data[k] = load_by_dir(TRANSF_DIRS[k])
    return data


# --------------------------------------------------------------------------
# Figure 9
# --------------------------------------------------------------------------
def figure9(data: dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.8))

    # (a) grouped bars: scenarios on x, 4 models per group
    x = np.arange(len(STRUCT_SCNS))
    width = 0.19
    for j, k in enumerate(FIG9_MODELS):
        means, stds = [], []
        for scn in STRUCT_SCNS:
            m, s = mean_std(fold_values(data[k], scn, "mean_f1"))
            means.append(m)
            stds.append(s)
        off = (j - (len(FIG9_MODELS) - 1) / 2) * width
        bars = ax1.bar(x + off, means, width, yerr=stds, color=MODEL_COLORS[k],
                       edgecolor="black", linewidth=0.4, error_kw=ERR_KW,
                       label=MODEL_LABELS[k])
        # values inside the bars (horizontal labels collide between the
        # narrow adjacent bars of the "Both" group)
        for xi, m in zip(x + off, means):
            ax1.text(xi, 0.015, f"{m:.2f}", ha="center", va="bottom",
                     fontsize=6, rotation=90, color="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(STRUCT_LABELS)
    ax1.set_xlabel("Available modality")
    ax1.set_ylabel("Macro F1")
    ax1.set_ylim(0, 0.78)  # headroom so the legend clears the error bars
    ax1.set_title("(a) Structured missing-modality performance", fontsize=9)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.5)

    # (b) design map: both_available (x) vs fnirs_missing (y)
    maj = json.load(open(EXP_DIR / "r2_stats.json", "r", encoding="utf-8"))
    maj_f1 = maj["baseline"]["majority_macro_f1"]["mean"]

    # manual label offsets (dx, dy in points) to avoid overlaps
    offsets = {
        "eeg": (4, 5), "fnirs": (5, 2), "early_fusion": (-5, 2),
        "two_tower": (5, -1), "masked_early_fusion": (-5, 0),
        "late_fusion": (5, -1), "robust_fusion_concat": (3, -10),
        "robust_fusion": (-3, 7), "transformer": (5, -1),
        "transformer_md02": (-4, -10),
    }
    for k in ALL_KEYS:
        bx = float(np.mean(fold_values(data[k], "both_available", "mean_f1")))
        by = float(np.mean(fold_values(data[k], "fnirs_missing", "mean_f1")))
        ax2.scatter(bx, by, s=28, color=MODEL_COLORS[k], edgecolor="black",
                    linewidth=0.5, zorder=3)
        dx, dy = offsets[k]
        ha = "left" if dx > 0 else "right"
        ax2.annotate(MODEL_LABELS[k], (bx, by), textcoords="offset points",
                     xytext=(dx, dy), fontsize=6.5, ha=ha)
    ax2.scatter(maj_f1, maj_f1, s=34, marker="X", color="white",
                edgecolor="black", linewidth=0.7, zorder=3)
    ax2.annotate("Majority class", (maj_f1, maj_f1),
                 textcoords="offset points", xytext=(-5, 5),
                 fontsize=6.5, ha="right")

    ax2.plot([0.30, 0.50], [0.30, 0.50], linestyle="--", color="0.4",
             linewidth=0.8, zorder=1)
    ax2.text(0.303, 0.532, "dashed line: no degradation ($y=x$)", fontsize=6.5,
             color="0.35", ha="left", va="top")
    ax2.set_xlim(0.30, 0.50)
    ax2.set_ylim(0.0, 0.55)
    ax2.set_xlabel("Macro F1 (both available)")
    ax2.set_ylabel("Macro F1 (fNIRS missing)")
    ax2.set_title("(b) Design map: robustness vs. performance", fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.3, linewidth=0.5)

    fig.tight_layout(w_pad=2.0)
    save(fig, "figure9_deep_baseline.pdf")

    print("  fig9a Macro F1 (mean±std), Both / EEG missing / fNIRS missing:")
    for k in FIG9_MODELS:
        row = []
        for scn in STRUCT_SCNS:
            m, s = mean_std(fold_values(data[k], scn, "mean_f1"))
            row.append(f"{m:.3f}±{s:.3f}")
        print(f"    {MODEL_LABELS[k]:26s} " + "  ".join(row))
    print("  fig9b design map (both_available, fnirs_missing):")
    for k in ALL_KEYS:
        bx = float(np.mean(fold_values(data[k], "both_available", "mean_f1")))
        by = float(np.mean(fold_values(data[k], "fnirs_missing", "mean_f1")))
        print(f"    {MODEL_LABELS[k]:26s} ({bx:.3f}, {by:.3f})")
    print(f"    {'Majority class':26s} ({maj_f1:.3f}, {maj_f1:.3f})")


# --------------------------------------------------------------------------
# Figure 3 (regenerated with 5 curves in panel (a); panel (b) unchanged)
# --------------------------------------------------------------------------
CURVE_STYLES = {  # key -> (marker, linestyle)
    "early_fusion": ("o", "-"),
    "robust_fusion_concat": ("s", "-"),
    "robust_fusion": ("^", "-"),
    "transformer": ("s", "--"),
    "transformer_md02": ("v", "-."),
}
CURVE_ORDER = ["early_fusion", "transformer", "transformer_md02",
               "robust_fusion_concat", "robust_fusion"]
PANEL_B_KEYS = ["early_fusion", "robust_fusion_concat", "robust_fusion"]


def figure3(data: dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.7))

    for k in CURVE_ORDER:
        means, stds = [], []
        for scn in RANDOM_SCNS:
            m, s = mean_std(fold_values(data[k], scn, "mean_f1"))
            means.append(m)
            stds.append(s)
        marker, ls = CURVE_STYLES[k]
        ax1.errorbar(RANDOM_PS, means, yerr=stds, marker=marker, linestyle=ls,
                     color=MODEL_COLORS[k], label=MODEL_LABELS[k],
                     elinewidth=0.8, capthick=0.8)
    ax1.set_xlabel("Random modality missing rate $p$")
    ax1.set_ylabel("Macro F1")
    ax1.set_title("(a) Random missing-rate degradation", fontsize=9)
    ax1.set_xticks(RANDOM_PS)
    ax1.set_ylim(bottom=0)
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    ax1.legend(frameon=False, loc="lower left", fontsize=6.8, ncol=2,
               columnspacing=0.9, handlelength=1.8)

    # panel (b): unchanged — the original 3 models only
    plot_structured_panel(ax2, data, ("mean_f1",), "Macro F1",
                          "(b) Structured missing-modality ablation")

    fig.tight_layout(w_pad=2.0)
    save(fig, "figure3_cls_robustness.pdf")

    print("  fig3a Macro F1 vs p (mean±std):")
    for k in CURVE_ORDER:
        row = []
        for scn in RANDOM_SCNS:
            m, s = mean_std(fold_values(data[k], scn, "mean_f1"))
            row.append(f"{m:.3f}±{s:.3f}")
        print(f"    {MODEL_LABELS[k]:26s} " + "  ".join(row))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all()
    figure9(data)
    figure3(data)


if __name__ == "__main__":
    main()
