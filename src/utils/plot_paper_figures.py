#!/usr/bin/env python3
"""Generate a comprehensive set of publication-quality figures for the REFED paper.

Style: Nature/NeurIPS-inspired, muted palette, clean axes, generous whitespace.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# -----------------------------------------------------------------------------
# Style configuration
# -----------------------------------------------------------------------------
sns.set_context("paper", font_scale=1.15)
sns.set_style("ticks")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["xtick.major.width"] = 0.8
plt.rcParams["ytick.major.width"] = 0.8
plt.rcParams["xtick.major.size"] = 4
plt.rcParams["ytick.major.size"] = 4
plt.rcParams["figure.dpi"] = 300

PALETTE = {
    "eeg": "#5B8FA8",              # muted teal
    "fnirs": "#E88D67",            # soft coral
    "early_fusion": "#8E8E8E",     # slate grey
    "two_tower": "#9EB3C2",        # light blue-grey
    "masked_early_fusion": "#B5838D",  # dusty rose
    "late_fusion": "#6A5ACD",      # slate blue
    "robust_fusion": "#2E6F9E",    # deep teal-blue (legacy)
    "robust_fusion_concat": "#7A9CC6",  # lighter teal-blue
    "robust_fusion_v2": "#2E6F9E", # deep teal-blue (proposed)
    "valence": "#5B8FA8",
    "arousal": "#E88D67",
    "both": "#7FB069",
    "eeg_missing": "#D4A373",
    "fnirs_missing": "#BC6C25",
}

MODEL_ORDER = [
    "eeg", "fnirs", "early_fusion", "two_tower",
    "masked_early_fusion", "late_fusion",
    "robust_fusion_concat", "robust_fusion_v2",
]
MODEL_LABELS = {
    "eeg": "EEG-only",
    "fnirs": "fNIRS-only",
    "early_fusion": "Early fusion",
    "two_tower": "Two-tower",
    "masked_early_fusion": "Masked early",
    "late_fusion": "Late fusion",
    "robust_fusion": "Robust fusion",
    "robust_fusion_concat": "Robust (concat)",
    "robust_fusion_v2": "Robust fusion",
}
# Short labels used only in bar-chart axes to avoid overlap.
PLOT_LABELS = {
    "eeg": "EEG",
    "fnirs": "fNIRS",
    "early_fusion": "Early",
    "two_tower": "2-tower",
    "masked_early_fusion": "Masked",
    "late_fusion": "Late",
    "robust_fusion": "Robust",
    "robust_fusion_concat": "Robust-C",
    "robust_fusion_v2": "Robust",
}


def load_summary(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_summaries(exp_dir: Path, task: str, names: list[str]) -> dict[str, dict]:
    out = {}
    for name in names:
        path = exp_dir / f"{task}_{name}" / "summary.json"
        if path.exists():
            out[name] = load_summary(path)
    return out


def savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", transparent=False)
    plt.close(fig)
    print(f"Saved {path}")


# -----------------------------------------------------------------------------
# Figure 1: Method pipeline (schematic)
# -----------------------------------------------------------------------------
def plot_pipeline(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.2, 1.0, 1.6, 1.2, "Raw\nREFED", PALETTE["eeg"]),
        (2.0, 1.0, 1.6, 1.2, "EEG\npreprocessing", PALETTE["eeg"]),
        (3.8, 1.0, 1.6, 1.2, "fNIRS\npreprocessing", PALETTE["fnirs"]),
        (5.6, 1.0, 1.6, 1.2, "Robust\nfusion", PALETTE["robust_fusion"]),
        (7.4, 1.0, 1.6, 1.2, "Emotion\noutputs", PALETTE["early_fusion"]),
    ]
    for x, y, w, h, txt, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="black",
                             linewidth=1.2, alpha=0.85, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=9, color="white", fontweight="bold", zorder=3)

    # Arrows
    arrow_style = dict(arrowstyle="->", color="#333333", lw=1.5,
                       connectionstyle="arc3,rad=0")
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        y1 = boxes[i][1] + boxes[i][3] / 2
        x2 = boxes[i + 1][0]
        y2 = boxes[i + 1][1] + boxes[i + 1][3] / 2
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=arrow_style)

    # Sub-labels
    details = [
        (2.0, 2.45, "64 ch × 1000 Hz → bandpower"),
        (3.8, 2.45, "51 ch × 47.6 Hz → HbO/HbR/HbT"),
        (5.6, 2.45, "cross-modal gating + reliability gate"),
        (7.4, 2.45, "valence / arousal cls + reg"),
    ]
    for x, y, txt in details:
        ax.text(x + 0.8, y, txt, ha="center", va="bottom", fontsize=8,
                color="#444444", style="italic")

    ax.set_title("Figure 1. End-to-end EEG-fNIRS affective computing pipeline",
                 fontsize=11, fontweight="bold", loc="left", x=0.0)
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Figure 2: Classification model comparison
# -----------------------------------------------------------------------------
def plot_cls_model_comparison(summaries: dict[str, dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    models = [m for m in MODEL_ORDER if m in summaries]
    labels = [PLOT_LABELS[m] for m in models]

    # Panel A: mean F1
    ax = axes[0]
    values = [summaries[m]["aggregated"]["both_available"]["mean_f1"] for m in models]
    colors = [PALETTE[m] for m in models]
    bars = ax.bar(labels, values, color=colors,
                  edgecolor="black", linewidth=0.6, width=0.6)
    ax.set_ylabel("Macro F1")
    ax.set_xlabel("Model")
    ax.set_ylim(0, max(values) * 1.25)
    ax.set_title("Full-modality classification F1", loc="left", fontsize=10)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    sns.despine(ax=ax)

    # Panel B: per-dimension F1
    ax = axes[1]
    x = np.arange(len(models))
    width = 0.32
    val_f1 = [summaries[m]["aggregated"]["both_available"]["valence"]["f1"] for m in models]
    aro_f1 = [summaries[m]["aggregated"]["both_available"]["arousal"]["f1"] for m in models]
    ax.bar(x - width / 2, val_f1, width, label="Valence", color=PALETTE["valence"],
           edgecolor="black", linewidth=0.6)
    ax.bar(x + width / 2, aro_f1, width, label="Arousal", color=PALETTE["arousal"],
           edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("F1 score")
    ax.set_xlabel("Model")
    max_val = max(max(val_f1), max(aro_f1))
    ax.set_ylim(0, max_val * 1.45)
    ax.set_title("Valence vs. arousal F1", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    sns.despine(ax=ax)

    plt.tight_layout()
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Figure 3: Classification robustness
# -----------------------------------------------------------------------------
def plot_cls_robustness(summaries: dict[str, dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))

    # Panel A: random missing rate curves
    ax = axes[0]
    for name in ["early_fusion", "robust_fusion_concat", "robust_fusion_v2"]:
        if name not in summaries:
            continue
        agg = summaries[name]["aggregated"]
        pts = []
        for scenario, metrics in agg.items():
            if scenario.startswith("random_p"):
                p = int(scenario.split("_p")[1]) / 100.0
                pts.append((p, metrics["mean_f1"]))
        pts.sort()
        ps, vals = zip(*pts)
        ax.plot(ps, vals, marker="o", label=MODEL_LABELS[name], color=PALETTE[name],
                linewidth=2, markersize=5)
    ax.set_xlabel("Random modality missing rate $p$ (0--1)")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(bottom=0)
    ax.set_title("Degradation under random dropout", loc="left", fontsize=10)
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.3)
    sns.despine(ax=ax)

    # Panel B: structured missing-modality ablation
    ax = axes[1]
    scenarios = ["both_available", "eeg_missing", "fnirs_missing"]
    scenario_labels = ["Both", "EEG missing", "fNIRS missing"]
    x = np.arange(len(scenarios))
    width = 0.32
    for j, name in enumerate(["early_fusion", "robust_fusion_concat", "robust_fusion_v2"]):
        if name not in summaries:
            continue
        vals = [summaries[name]["aggregated"][s]["mean_f1"] for s in scenarios]
        offset = width * (j - 0.5)
        ax.bar(x + offset, vals, width, label=MODEL_LABELS[name],
               color=PALETTE[name], edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels)
    ax.set_ylabel("Macro F1")
    ax.set_xlabel("Available modality")
    ax.set_title("Structured missing-modality ablation", loc="left", fontsize=10)
    ax.legend(frameon=False)
    sns.despine(ax=ax)

    plt.tight_layout()
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Figure 4: Regression model comparison
# -----------------------------------------------------------------------------
def plot_reg_model_comparison(summaries: dict[str, dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    models = [m for m in MODEL_ORDER if m in summaries]
    labels = [PLOT_LABELS[m] for m in models]

    # Panel A: mean CCC
    ax = axes[0]
    values = [summaries[m]["aggregated"]["both_available"]["mean_ccc"] for m in models]
    bars = ax.bar(labels, values,
                  color=[PALETTE[m] for m in models],
                  edgecolor="black", linewidth=0.6, width=0.6)
    ax.set_ylabel("Mean CCC")
    ax.set_xlabel("Model")
    ax.set_title("Concordance correlation", loc="left", fontsize=10)
    ax.set_ylim(bottom=min(0, min(values) * 1.2), top=max(values) * 1.4)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.005 if val >= 0 else -0.015),
                f"{val:.3f}", ha="center", va="bottom" if val >= 0 else "top",
                fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    sns.despine(ax=ax)

    # Panel B: per-dimension CCC
    ax = axes[1]
    x = np.arange(len(models))
    width = 0.32
    val_ccc = [summaries[m]["aggregated"]["both_available"]["valence"]["ccc"] for m in models]
    aro_ccc = [summaries[m]["aggregated"]["both_available"]["arousal"]["ccc"] for m in models]
    ax.bar(x - width / 2, val_ccc, width, label="Valence", color=PALETTE["valence"],
           edgecolor="black", linewidth=0.6)
    ax.bar(x + width / 2, aro_ccc, width, label="Arousal", color=PALETTE["arousal"],
           edgecolor="black", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("CCC")
    ax.set_xlabel("Model")
    ax.set_title("CCC by dimension", loc="left", fontsize=10)
    ax.legend(frameon=False)
    sns.despine(ax=ax)

    # Panel C: mean MAE
    ax = axes[2]
    values = [summaries[m]["aggregated"]["both_available"]["mean_mae"] for m in models]
    bars = ax.bar(labels, values,
                  color=[PALETTE[m] for m in models],
                  edgecolor="black", linewidth=0.6, width=0.6)
    ax.set_ylabel("Mean MAE (SAM units, 0--255)")
    ax.set_xlabel("Model")
    ax.set_title("Mean absolute error", loc="left", fontsize=10)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    sns.despine(ax=ax)

    plt.tight_layout()
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Figure 5: Regression robustness
# -----------------------------------------------------------------------------
def plot_reg_robustness(summaries: dict[str, dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))

    # Panel A: CCC vs missing rate
    ax = axes[0]
    for name in ["early_fusion", "robust_fusion_concat", "robust_fusion_v2"]:
        if name not in summaries:
            continue
        agg = summaries[name]["aggregated"]
        pts = []
        for scenario, metrics in agg.items():
            if scenario.startswith("random_p"):
                p = int(scenario.split("_p")[1]) / 100.0
                pts.append((p, metrics["mean_ccc"]))
        pts.sort()
        ps, vals = zip(*pts)
        ax.plot(ps, vals, marker="o", label=MODEL_LABELS[name], color=PALETTE[name],
                linewidth=2, markersize=5)
    ax.set_xlabel("Random modality missing rate $p$ (0--1)")
    ax.set_ylabel("Mean CCC")
    ax.set_title("CCC degradation", loc="left", fontsize=10)
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.3)
    sns.despine(ax=ax)

    # Panel B: MAE vs missing rate
    ax = axes[1]
    for name in ["early_fusion", "robust_fusion_concat", "robust_fusion_v2"]:
        if name not in summaries:
            continue
        agg = summaries[name]["aggregated"]
        pts = []
        for scenario, metrics in agg.items():
            if scenario.startswith("random_p"):
                p = int(scenario.split("_p")[1]) / 100.0
                pts.append((p, metrics["mean_mae"]))
        pts.sort()
        ps, vals = zip(*pts)
        ax.plot(ps, vals, marker="s", label=MODEL_LABELS[name], color=PALETTE[name],
                linewidth=2, markersize=5)
    ax.set_xlabel("Random modality missing rate $p$ (0--1)")
    ax.set_ylabel("Mean MAE (SAM units, 0--255)")
    ax.set_title("MAE change", loc="left", fontsize=10)
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.3)
    sns.despine(ax=ax)

    plt.tight_layout()
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Figure 6: Per-subject distribution
# -----------------------------------------------------------------------------
def extract_per_subject(summaries: dict[str, dict], task: str, metric: str) -> dict[str, list[float]]:
    """Return {model: [value per subject]} for both_available scenario."""
    out = {}
    for name, summary in summaries.items():
        vals = []
        for fold in summary.get("fold_results", []):
            scenario = fold["scenarios"]["both_available"]
            if task == "classification":
                vals.append(scenario[metric])
            else:
                vals.append(scenario[metric])
        out[name] = vals
    return out


def plot_per_subject_distribution(cls_summaries: dict[str, dict],
                                   reg_summaries: dict[str, dict],
                                   output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    # Classification F1 boxplot
    ax = axes[0]
    data = extract_per_subject(cls_summaries, "classification", "mean_f1")
    models = [m for m in MODEL_ORDER if m in data]
    bp = ax.boxplot([data[m] for m in models],
                    patch_artist=True, widths=0.6,
                    medianprops=dict(color="black", linewidth=1.2))
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(PALETTE[m])
        patch.set_alpha(0.8)
        patch.set_edgecolor("black")
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15)
    ax.set_ylabel("Macro F1")
    ax.set_xlabel("Model")
    ax.set_title("Per-subject F1 distribution", loc="left", fontsize=10)
    sns.despine(ax=ax)

    # Regression CCC boxplot
    ax = axes[1]
    data = extract_per_subject(reg_summaries, "regression", "mean_ccc")
    models = [m for m in MODEL_ORDER if m in data]
    bp = ax.boxplot([data[m] for m in models],
                    patch_artist=True, widths=0.6,
                    medianprops=dict(color="black", linewidth=1.2))
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(PALETTE[m])
        patch.set_alpha(0.8)
        patch.set_edgecolor("black")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15)
    ax.set_ylabel("Mean CCC")
    ax.set_xlabel("Model")
    ax.set_title("Per-subject CCC distribution", loc="left", fontsize=10)
    sns.despine(ax=ax)

    plt.tight_layout()
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Figure 7: Label distribution
# -----------------------------------------------------------------------------
def plot_label_distribution(processed_dir: Path, output_path: Path) -> None:
    all_val = []
    all_aro = []
    for npz_path in sorted(processed_dir.glob("subject_*.npz")):
        arr = np.load(npz_path)
        all_val.append(arr["valence"])
        all_aro.append(arr["arousal"])
    val = np.concatenate(all_val).ravel()
    aro = np.concatenate(all_aro).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))

    ax = axes[0]
    ax.hist(val, bins=64, color=PALETTE["valence"], edgecolor="white", alpha=0.85)
    ax.axvline(128, color="black", linestyle="--", linewidth=1.2, label="threshold=128")
    ax.set_xlabel("Valence label (0–255)")
    ax.set_ylabel("Count")
    ax.set_title("Valence distribution", loc="left", fontsize=10)
    ax.legend(frameon=False)
    sns.despine(ax=ax)

    ax = axes[1]
    ax.hist(aro, bins=64, color=PALETTE["arousal"], edgecolor="white", alpha=0.85)
    ax.axvline(128, color="black", linestyle="--", linewidth=1.2, label="threshold=128")
    ax.set_xlabel("Arousal label (0–255)")
    ax.set_ylabel("Count")
    ax.set_title("Arousal distribution", loc="left", fontsize=10)
    ax.legend(frameon=False)
    sns.despine(ax=ax)

    plt.tight_layout()
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Figure 8: Heatmap of per-subject, per-model performance
# -----------------------------------------------------------------------------
def plot_subject_model_heatmap(cls_summaries: dict[str, dict],
                                reg_summaries: dict[str, dict],
                                output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))

    models = [m for m in MODEL_ORDER if m in cls_summaries]
    n_subjects = len(cls_summaries[models[0]]["fold_results"])
    subjects = [f"S{i+1:02d}" for i in range(n_subjects)]

    # Classification F1 heatmap
    ax = axes[0]
    mat_cls = np.zeros((len(models), n_subjects))
    for i, m in enumerate(models):
        for j, fold in enumerate(cls_summaries[m]["fold_results"]):
            mat_cls[i, j] = fold["scenarios"]["both_available"]["mean_f1"]
    sns.heatmap(mat_cls, xticklabels=subjects, yticklabels=[MODEL_LABELS[m] for m in models],
                cmap="YlGnBu", vmin=0, vmax=1, linewidths=0.5, ax=ax,
                cbar_kws={"label": "Macro F1"})
    ax.set_title("Classification F1 per subject", loc="left", fontsize=10)
    ax.tick_params(axis="x", labelsize=6)

    # Regression CCC heatmap
    ax = axes[1]
    models = [m for m in MODEL_ORDER if m in reg_summaries]
    mat_reg = np.zeros((len(models), n_subjects))
    for i, m in enumerate(models):
        for j, fold in enumerate(reg_summaries[m]["fold_results"]):
            mat_reg[i, j] = fold["scenarios"]["both_available"]["mean_ccc"]
    sns.heatmap(mat_reg, xticklabels=subjects, yticklabels=[MODEL_LABELS[m] for m in models],
                cmap="RdYlBu_r", center=0, linewidths=0.5, ax=ax,
                cbar_kws={"label": "Mean CCC"})
    ax.set_title("Regression CCC per subject", loc="left", fontsize=10)
    ax.tick_params(axis="x", labelsize=6)

    plt.tight_layout()
    savefig(fig, output_path)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--processed-dir", type=Path,
                        default=Path("data/processed/refed_features_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    cls_summaries = get_summaries(args.exp_dir, "cls", MODEL_ORDER)
    reg_summaries = get_summaries(args.exp_dir, "reg", MODEL_ORDER)

    if not cls_summaries and not reg_summaries:
        print("No summaries found.")
        return 1

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    plot_pipeline(out / "figure1_pipeline.pdf")
    if cls_summaries:
        plot_cls_model_comparison(cls_summaries, out / "figure2_cls_model_comparison.pdf")
        plot_cls_robustness(cls_summaries, out / "figure3_cls_robustness.pdf")
    if reg_summaries:
        plot_reg_model_comparison(reg_summaries, out / "figure4_reg_model_comparison.pdf")
        plot_reg_robustness(reg_summaries, out / "figure5_reg_robustness.pdf")
    if cls_summaries and reg_summaries:
        plot_per_subject_distribution(cls_summaries, reg_summaries,
                                      out / "figure6_per_subject_distribution.pdf")
        plot_subject_model_heatmap(cls_summaries, reg_summaries,
                                   out / "figure8_subject_model_heatmap.pdf")
    if args.processed_dir.exists():
        plot_label_distribution(args.processed_dir, out / "figure7_label_distribution.pdf")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
