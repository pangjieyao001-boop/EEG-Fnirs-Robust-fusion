#!/usr/bin/env python3
"""Auto-update LaTeX result tables in paper/sections/results.tex."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def load_summary(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def per_fold_values(summary: dict, scenario: str, metric: str) -> np.ndarray:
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


def model_label(name: str) -> str:
    mapping = {
        "eeg": "EEG-only",
        "fnirs": "fNIRS-only",
        "early_fusion": "Early fusion",
        "robust_fusion": "Robust fusion",
        "robust_fusion_v2": "Robust fusion",
        "robust_fusion_concat": "Robust fusion (concat)",
        "two_tower": "Two-tower (no dropout)",
        "masked_early_fusion": "Masked early fusion",
        "late_fusion": "Late fusion",
    }
    return mapping.get(name, name.replace("_", " ").title())


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    diff = diff[~np.isnan(diff)]
    if len(diff) == 0:
        return float("nan")
    try:
        return float(wilcoxon(diff).pvalue)
    except ValueError:
        return float("nan")


def fmt(m: float, s: float, decimals: int = 3) -> str:
    return f"{m:.{decimals}f}$\\pm${s:.{decimals}f}"


def build_table_i(exp_dir: Path) -> str:
    models = ["eeg", "fnirs", "early_fusion", "two_tower",
              "masked_early_fusion", "late_fusion", "robust_fusion_concat",
              "robust_fusion_v2"]
    rows = []
    for name in models:
        cls_path = exp_dir / f"cls_{name}" / "summary.json"
        reg_path = exp_dir / f"reg_{name}" / "summary.json"
        if not cls_path.exists():
            continue
        cs = load_summary(cls_path)
        vf = per_fold_values(cs, "both_available", "valence.f1")
        af = per_fold_values(cs, "both_available", "arousal.f1")
        mf = per_fold_values(cs, "both_available", "mean_f1")
        auc = per_fold_values(cs, "both_available", "mean_auc")
        if reg_path.exists():
            rs = load_summary(reg_path)
            ccc = per_fold_values(rs, "both_available", "mean_ccc")
            mae = per_fold_values(rs, "both_available", "mean_mae")
            reg_cell = f"{fmt(ccc.mean(), ccc.std())} & {fmt(mae.mean(), mae.std(), 1)}"
        else:
            reg_cell = "-- & --"
        rows.append(
            f"{model_label(name)} & {fmt(vf.mean(), vf.std())} & "
            f"{fmt(af.mean(), af.std())} & {fmt(mf.mean(), mf.std())} & "
            f"{fmt(auc.mean(), auc.std())} & {reg_cell} \\\\"
        )
    return "\n".join(rows)


def build_table_ii(exp_dir: Path) -> str:
    models = ["eeg", "fnirs", "early_fusion", "two_tower",
              "masked_early_fusion", "late_fusion", "robust_fusion_concat",
              "robust_fusion_v2"]
    scenarios = ["both_available", "eeg_missing", "fnirs_missing"]
    rows = []
    for name in models:
        cls_path = exp_dir / f"cls_{name}" / "summary.json"
        reg_path = exp_dir / f"reg_{name}" / "summary.json"
        if not cls_path.exists():
            continue
        cs = load_summary(cls_path)
        rs = load_summary(reg_path) if reg_path.exists() else None
        parts = [model_label(name)]
        for sc in scenarios:
            f1 = per_fold_values(cs, sc, "mean_f1")
            parts.append(fmt(f1.mean(), f1.std()))
        for sc in scenarios:
            if rs is not None:
                ccc = per_fold_values(rs, sc, "mean_ccc")
                mae = per_fold_values(rs, sc, "mean_mae")
                parts.append(f"{fmt(ccc.mean(), ccc.std())} / {fmt(mae.mean(), mae.std(), 1)}")
            else:
                parts.append("--")
        rows.append(" & ".join(parts) + " \\\\")
    return "\n".join(rows)


def replace_table(tex: str, label: str, new_rows: str) -> str:
    pattern = rf"(\\label\{{{label}\}}.*?\\begin\{{tabular\}}.*?\\midrule\n)(.*?)(\n\\bottomrule)"
    match = re.search(pattern, tex, re.DOTALL)
    if not match:
        raise ValueError(f"Could not locate table {label}")
    return tex[:match.start(2)] + new_rows + tex[match.end(2):]


def main() -> int:
    exp_dir = Path("experiments")
    tex_path = Path("paper/sections/results.tex")
    tex = tex_path.read_text(encoding="utf-8")

    tex = replace_table(tex, "tab:full_results", build_table_i(exp_dir))
    tex = replace_table(tex, "tab:missing_scenarios", build_table_ii(exp_dir))

    tex_path.write_text(tex, encoding="utf-8")
    print(f"Updated {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
