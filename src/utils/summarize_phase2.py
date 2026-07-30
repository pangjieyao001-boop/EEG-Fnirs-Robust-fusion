#!/usr/bin/env python3
"""Compute Phase-2 aggregate statistics and LaTeX table rows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def load_summary(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def per_fold_values(summary: dict, scenario: str, metric: str) -> np.ndarray:
    """Return array of per-fold values for a given scenario/metric.

    ``metric`` can be a top-level key such as ``mean_f1`` or a dotted path
    such as ``valence.f1`` to access nested per-dimension metrics.
    """
    keys = metric.split(".")
    vals = []
    for fr in summary["fold_results"]:
        m = fr["scenarios"][scenario]
        for k in keys:
            if isinstance(m, dict) and k in m:
                m = m[k]
            else:
                m = np.nan
                break
        vals.append(m)
    return np.asarray(vals, dtype=float)


def fmt(mean: float, std: float, decimals: int = 3) -> str:
    return f"{mean:.{decimals}f}$\\pm${std:.{decimals}f}"


def model_label(name: str) -> str:
    return name.replace("_", " ").title()


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    diff = diff[~np.isnan(diff)]
    if len(diff) == 0:
        return float("nan")
    try:
        return float(wilcoxon(diff).pvalue)
    except ValueError:
        return float("nan")


def main() -> int:
    exp_dir = Path("experiments")

    cls_models = ["eeg", "fnirs", "early_fusion", "two_tower",
                  "masked_early_fusion", "late_fusion", "robust_fusion"]
    reg_models = cls_models

    # Table I: full-modality results
    print("=" * 70)
    print("Table I: Full-modality results")
    print("=" * 70)
    header = "Model & Val. F1 & Aro. F1 & Macro F1 & AUC & Mean CCC & MAE"
    print(header)
    for name in cls_models:
        path = exp_dir / f"cls_{name}" / "summary.json"
        if not path.exists():
            continue
        s = load_summary(path)
        vals = {}
        for metric in ["valence.f1", "arousal.f1", "mean_f1", "mean_auc"]:
            vals[metric] = per_fold_values(s, "both_available", metric)
        reg_path = exp_dir / f"reg_{name}" / "summary.json"
        if reg_path.exists():
            rs = load_summary(reg_path)
            ccc = per_fold_values(rs, "both_available", "mean_ccc")
            mae = per_fold_values(rs, "both_available", "mean_mae")
        else:
            ccc = np.full_like(vals["mean_f1"], np.nan)
            mae = ccc
        row = (
            f"{model_label(name):13s} & "
            f"{vals['valence.f1'].mean():.3f}$\\pm${vals['valence.f1'].std():.3f} & "
            f"{vals['arousal.f1'].mean():.3f}$\\pm${vals['arousal.f1'].std():.3f} & "
            f"{vals['mean_f1'].mean():.3f}$\\pm${vals['mean_f1'].std():.3f} & "
            f"{vals['mean_auc'].mean():.3f}$\\pm${vals['mean_auc'].std():.3f} & "
            f"{ccc.mean():.3f}$\\pm${ccc.std():.3f} & "
            f"{mae.mean():.1f}$\\pm${mae.std():.1f} \\\\"
        )
        print(row)

    # Table II: missing-modality results
    print("\n" + "=" * 70)
    print("Table II: Missing-modality results")
    print("=" * 70)
    scenarios = ["both_available", "eeg_missing", "fnirs_missing"]
    print("Model & Both (F1) & EEG miss (F1) & fNIRS miss (F1) & "
          "Both (CCC/MAE) & EEG miss (CCC/MAE) & fNIRS miss (CCC/MAE)")
    for name in cls_models:
        cls_path = exp_dir / f"cls_{name}" / "summary.json"
        reg_path = exp_dir / f"reg_{name}" / "summary.json"
        if not cls_path.exists():
            continue
        cs = load_summary(cls_path)
        rs = load_summary(reg_path) if reg_path.exists() else None
        parts = [model_label(name)]
        for sc in scenarios:
            f1 = per_fold_values(cs, sc, "mean_f1")
            parts.append(f"{f1.mean():.3f}$\\pm${f1.std():.3f}")
        for sc in scenarios:
            if rs is not None:
                ccc = per_fold_values(rs, sc, "mean_ccc")
                mae = per_fold_values(rs, sc, "mean_mae")
                parts.append(f"{ccc.mean():.3f}$\\pm${ccc.std():.3f} / {mae.mean():.1f}$\\pm${mae.std():.1f}")
            else:
                parts.append("--")
        print(" & ".join(parts) + " \\\\")

    # Wilcoxon tests
    print("\n" + "=" * 70)
    print("Wilcoxon signed-rank tests vs. robust_fusion")
    print("=" * 70)
    for task, metric in [("classification", "mean_f1"), ("regression", "mean_ccc")]:
        print(f"\n--- {task} ---")
        prefix = "cls" if task == "classification" else "reg"
        ref = load_summary(exp_dir / f"{prefix}_robust_fusion" / "summary.json")
        for name in ["early_fusion", "two_tower", "masked_early_fusion", "late_fusion"]:
            path = exp_dir / f"{prefix}_{name}" / "summary.json"
            if not path.exists():
                continue
            s = load_summary(path)
            for sc in scenarios:
                a = per_fold_values(ref, sc, metric)
                b = per_fold_values(s, sc, metric)
                p = wilcoxon_p(a, b)
                print(f"{name:22s} {sc:18s} p={p:.4f} (robust={a.mean():.3f}, cmp={b.mean():.3f})")

    # Ablation summary
    print("\n" + "=" * 70)
    print("Dropout-probability ablation (classification)")
    print("=" * 70)
    for p in [0.0, 0.1, 0.2, 0.3, 0.5]:
        tag = f"p{int(p*100):02d}"
        path = exp_dir / f"cls_robust_fusion_{tag}" / "summary.json"
        if not path.exists():
            continue
        s = load_summary(path)
        both = per_fold_values(s, "both_available", "mean_f1")
        fnirs_miss = per_fold_values(s, "fnirs_missing", "mean_f1")
        eeg_miss = per_fold_values(s, "eeg_missing", "mean_f1")
        print(f"p={p:.1f}  both={both.mean():.3f}±{both.std():.3f}  "
              f"fNIRS miss={fnirs_miss.mean():.3f}±{fnirs_miss.std():.3f}  "
              f"EEG miss={eeg_miss.mean():.3f}±{eeg_miss.std():.3f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
