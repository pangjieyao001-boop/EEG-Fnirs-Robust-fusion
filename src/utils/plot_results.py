#!/usr/bin/env python3
"""Generate paper-ready figures from experiment summaries."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_summary(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def model_label(name: str) -> str:
    mapping = {
        "early_fusion": "Early fusion",
        "robust_fusion": "Robust fusion",
        "two_tower": "Two-tower (no dropout)",
        "masked_early_fusion": "Masked early fusion",
        "late_fusion": "Late fusion",
        "eeg": "EEG-only",
        "fnirs": "fNIRS-only",
    }
    return mapping.get(name, name.replace("_", " ").title())


def plot_robustness_curves(
    summaries: dict[str, dict],
    task: str,
    metric: str,
    output_path: Path,
    figsize: tuple[float, float] = (3.5, 2.5),
) -> None:
    """Plot missing-rate robustness curves for multiple models."""
    plt.figure(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(summaries)))
    for i, (model_name, summary) in enumerate(summaries.items()):
        agg = summary["aggregated"]
        rates = []
        values = []
        for scenario, metrics in agg.items():
            if scenario.startswith("random_p"):
                p = int(scenario.split("_p")[1]) / 100.0
                rates.append(p)
                values.append(metrics[metric])
        if not rates:
            continue
        rates, values = zip(*sorted(zip(rates, values)))
        label = model_label(model_name)
        plt.plot(rates, values, marker="o", label=label, color=colors[i], linewidth=1.5)

    plt.xlabel("Modality missing rate $p$")
    if metric == "mean_f1":
        plt.ylabel("Macro F1")
    elif metric == "mean_ccc":
        plt.ylabel("Mean CCC")
    elif metric == "mean_mae":
        plt.ylabel("Mean MAE")
    else:
        plt.ylabel(metric)
    plt.ylim(bottom=0)
    plt.legend(frameon=False, fontsize="small")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")


def plot_model_comparison(
    summaries: dict[str, dict],
    task: str,
    scenario: str,
    metric: str,
    output_path: Path,
    figsize: tuple[float, float] = (4.5, 2.5),
) -> None:
    """Bar chart comparing models under a fixed scenario."""
    model_names = list(summaries.keys())
    values = [summaries[m]["aggregated"][scenario][metric] for m in model_names]
    labels = [model_label(m) for m in model_names]
    colors = ["#3498db" if "robust" in m else "#95a5a6" for m in model_names]

    plt.figure(figsize=figsize)
    bars = plt.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    plt.xticks(rotation=25, ha="right", fontsize="small")
    if metric == "mean_f1":
        plt.ylabel("Macro F1")
    elif metric == "mean_ccc":
        plt.ylabel("Mean CCC")
    else:
        plt.ylabel(metric)
    plt.ylim(bottom=0)
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                 ha="center", va="bottom", fontsize="x-small")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")


def plot_dropout_ablation(
    exp_dir: Path,
    output_path: Path,
    figsize: tuple[float, float] = (3.5, 2.5),
) -> None:
    """Plot classification Macro F1 vs. training modality-dropout probability."""
    probs = [0.0, 0.1, 0.2, 0.3, 0.5]
    both_vals, eeg_vals, fnirs_vals = [], [], []
    for p in probs:
        tag = f"p{int(p * 100):02d}"
        path = exp_dir / f"cls_robust_fusion_{tag}" / "summary.json"
        if not path.exists():
            both_vals.append(np.nan)
            eeg_vals.append(np.nan)
            fnirs_vals.append(np.nan)
            continue
        s = load_summary(path)
        both_vals.append(s["aggregated"]["both_available"]["mean_f1"])
        eeg_vals.append(s["aggregated"]["eeg_missing"]["mean_f1"])
        fnirs_vals.append(s["aggregated"]["fnirs_missing"]["mean_f1"])

    plt.figure(figsize=figsize)
    plt.plot(probs, both_vals, marker="o", label="Both available", linewidth=1.5)
    plt.plot(probs, eeg_vals, marker="s", label="EEG missing", linewidth=1.5)
    plt.plot(probs, fnirs_vals, marker="^", label="fNIRS missing", linewidth=1.5)
    plt.xlabel("Training modality-dropout probability $p$")
    plt.ylabel("Macro F1")
    plt.ylim(bottom=0)
    plt.legend(frameon=False, fontsize="small")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True, help="experiments/ root")
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_cls_models = ["eeg", "fnirs", "early_fusion", "two_tower",
                      "masked_early_fusion", "late_fusion", "robust_fusion"]
    all_reg_models = all_cls_models

    # Classification robustness: multiple baselines
    cls_models = {}
    for name in ["early_fusion", "robust_fusion", "two_tower",
                 "masked_early_fusion", "late_fusion"]:
        path = args.exp_dir / f"cls_{name}" / "summary.json"
        if path.exists():
            cls_models[name] = load_summary(path)
    if cls_models:
        plot_robustness_curves(
            cls_models, "classification", "mean_f1",
            args.output_dir / "cls_robustness_curve.pdf",
        )

    # Classification model comparison (both available)
    cls_all = {}
    for name in all_cls_models:
        path = args.exp_dir / f"cls_{name}" / "summary.json"
        if path.exists():
            cls_all[name] = load_summary(path)
    if cls_all:
        plot_model_comparison(
            cls_all, "classification", "both_available", "mean_f1",
            args.output_dir / "cls_model_comparison.pdf",
        )

    # Regression robustness and comparison
    reg_models = {}
    for name in ["early_fusion", "robust_fusion", "two_tower",
                 "masked_early_fusion", "late_fusion"]:
        path = args.exp_dir / f"reg_{name}" / "summary.json"
        if path.exists():
            reg_models[name] = load_summary(path)
    if reg_models:
        plot_robustness_curves(
            reg_models, "regression", "mean_ccc",
            args.output_dir / "reg_robustness_curve_ccc.pdf",
        )
        plot_robustness_curves(
            reg_models, "regression", "mean_mae",
            args.output_dir / "reg_robustness_curve_mae.pdf",
        )

    reg_all = {}
    for name in all_reg_models:
        path = args.exp_dir / f"reg_{name}" / "summary.json"
        if path.exists():
            reg_all[name] = load_summary(path)
    if reg_all:
        plot_model_comparison(
            reg_all, "regression", "both_available", "mean_ccc",
            args.output_dir / "reg_model_comparison_ccc.pdf",
        )

    # Dropout ablation
    plot_dropout_ablation(
        args.exp_dir,
        args.output_dir / "dropout_ablation.pdf",
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
