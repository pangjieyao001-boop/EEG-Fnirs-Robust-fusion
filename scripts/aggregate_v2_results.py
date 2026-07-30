#!/usr/bin/env python3
"""Aggregate v2-config LOSO results (baselines + robust fusion + ablation).

Prints old-vs-new comparison tables for the paper and saves a machine-readable
JSON to experiments/v2_aggregated.json for downstream table/figure updates.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

from scipy.stats import wilcoxon

EXP = Path(__file__).resolve().parent.parent / "experiments"

# (paper row label, old dir, new v2 dir)
MODELS_CLS = [
    ("EEG-only",            "cls_eeg",                "cls_eeg_v2"),
    ("fNIRS-only",          "cls_fnirs",              "cls_fnirs_v2"),
    ("Early fusion",        "cls_early_fusion",       "cls_early_fusion_v2"),
    ("Two-tower (no drop)", "cls_two_tower",          "cls_two_tower_v2"),
    ("Masked early fusion", "cls_masked_early_fusion","cls_masked_early_fusion_v2"),
    ("Late fusion",         "cls_late_fusion",        "cls_late_fusion_v2"),
    ("Robust (concat)",     "cls_robust_fusion_concat","cls_robust_fusion_concat"),
    ("Robust (gated)",      "cls_robust_fusion_v2",   "cls_robust_fusion_v2"),
]
MODELS_REG = [
    ("EEG-only",            "reg_eeg",                "reg_eeg_v2"),
    ("fNIRS-only",          "reg_fnirs",              "reg_fnirs_v2"),
    ("Early fusion",        "reg_early_fusion",       "reg_early_fusion_v2"),
    ("Two-tower (no drop)", "reg_two_tower",          "reg_two_tower_v2"),
    ("Masked early fusion", "reg_masked_early_fusion","reg_masked_early_fusion_v2"),
    ("Late fusion",         "reg_late_fusion",        "reg_late_fusion_v2"),
    ("Robust (concat)",     "reg_robust_fusion_concat","reg_robust_fusion_concat"),
    ("Robust (gated)",      "reg_robust_fusion_v2",   "reg_robust_fusion_v2"),
]
SCENARIOS = ["both_available", "eeg_missing", "fnirs_missing"]


def load(name: str) -> list[dict]:
    d = json.loads((EXP / name / "summary.json").read_text(encoding="utf-8"))
    return d["fold_results"]


def vals(fr: list[dict], scn: str, metric: str, dim: str | None = None) -> list[float]:
    out = []
    for f in fr:
        s = f["scenarios"][scn]
        out.append(s[dim][metric] if dim else s[metric])
    return out


def ms(v: list[float]) -> str:
    return f"{st.mean(v):.3f}±{st.stdev(v):.3f}"


def wilx(a: list[float], b: list[float]) -> float:
    try:
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return float("nan")


def main() -> int:
    out: dict = {"classification": {}, "regression": {}, "wilcoxon": {}}

    print("=" * 96)
    print("CLASSIFICATION  (Macro F1 mean±std, 32 LOSO folds)  —  old v1 config  →  new v2 config")
    print("=" * 96)
    header = f"{'Model':<22}{'Scenario':<14}{'OLD':>18}{'NEW':>18}{'Δ mean':>8}"
    print(header)
    print("-" * 96)
    for label, old, new in MODELS_CLS:
        fr_new = load(new)
        fr_old = load(old)
        row: dict = {}
        for scn in SCENARIOS:
            vn = vals(fr_new, scn, "mean_f1")
            vo = vals(fr_old, scn, "mean_f1")
            row[scn] = {"new_mean": st.mean(vn), "new_std": st.stdev(vn),
                        "old_mean": st.mean(vo), "old_std": st.stdev(vo)}
            print(f"{label:<22}{scn:<14}{ms(vo):>18}{ms(vn):>18}{st.mean(vn)-st.mean(vo):>+8.3f}")
        # valence/arousal split, full modality
        for dim in ("valence", "arousal"):
            row[f"{dim}_f1"] = {"new_mean": st.mean(vals(fr_new, "both_available", "f1", dim)),
                                "new_std": st.stdev(vals(fr_new, "both_available", "f1", dim))}
        row["auc"] = {"new_mean": st.mean(vals(fr_new, "both_available", "mean_auc")),
                      "new_std": st.stdev(vals(fr_new, "both_available", "mean_auc"))}
        out["classification"][label] = row
        print("-" * 96)

    print()
    print("=" * 96)
    print("REGRESSION  (mean CCC / MAE, 32 LOSO folds)  —  old v1 config  →  new v2 config")
    print("=" * 96)
    print(f"{'Model':<22}{'Scenario':<14}{'OLD CCC':>16}{'NEW CCC':>16}{'OLD MAE':>14}{'NEW MAE':>14}")
    print("-" * 96)
    for label, old, new in MODELS_REG:
        fr_new = load(new)
        fr_old = load(old)
        row = {}
        for scn in SCENARIOS:
            cn, co = vals(fr_new, scn, "mean_ccc"), vals(fr_old, scn, "mean_ccc")
            mn, mo = vals(fr_new, scn, "mean_mae"), vals(fr_old, scn, "mean_mae")
            row[scn] = {"ccc_new": [st.mean(cn), st.stdev(cn)], "ccc_old": [st.mean(co), st.stdev(co)],
                        "mae_new": [st.mean(mn), st.stdev(mn)], "mae_old": [st.mean(mo), st.stdev(mo)]}
            print(f"{label:<22}{scn:<14}{ms(co):>16}{ms(cn):>16}{ms(mo):>14}{ms(mn):>14}")
        out["regression"][label] = row
        print("-" * 96)

    # Key Wilcoxon comparisons on NEW data (paper's headline claims)
    print()
    print("=" * 96)
    print("KEY WILCOXON TESTS (NEW v2 data, paired across 32 folds)")
    print("=" * 96)
    gated = load("cls_robust_fusion_v2")
    tests = [
        ("fNIRS-miss: gated vs early fusion",
         vals(gated, "fnirs_missing", "mean_f1"),
         vals(load("cls_early_fusion_v2"), "fnirs_missing", "mean_f1")),
        ("fNIRS-miss: gated vs two-tower(no drop)",
         vals(gated, "fnirs_missing", "mean_f1"),
         vals(load("cls_two_tower_v2"), "fnirs_missing", "mean_f1")),
        ("fNIRS-miss: gated vs concat",
         vals(gated, "fnirs_missing", "mean_f1"),
         vals(load("cls_robust_fusion_concat"), "fnirs_missing", "mean_f1")),
        ("fNIRS-miss: gated vs masked early",
         vals(gated, "fnirs_missing", "mean_f1"),
         vals(load("cls_masked_early_fusion_v2"), "fnirs_missing", "mean_f1")),
        ("fNIRS-miss: gated vs late fusion",
         vals(gated, "fnirs_missing", "mean_f1"),
         vals(load("cls_late_fusion_v2"), "fnirs_missing", "mean_f1")),
        ("Full: gated vs early fusion",
         vals(gated, "both_available", "mean_f1"),
         vals(load("cls_early_fusion_v2"), "both_available", "mean_f1")),
        ("Full: gated vs late fusion",
         vals(gated, "both_available", "mean_f1"),
         vals(load("cls_late_fusion_v2"), "both_available", "mean_f1")),
        ("Full: gated vs concat",
         vals(gated, "both_available", "mean_f1"),
         vals(load("cls_robust_fusion_concat"), "both_available", "mean_f1")),
        ("EEG-miss: gated vs early fusion",
         vals(gated, "eeg_missing", "mean_f1"),
         vals(load("cls_early_fusion_v2"), "eeg_missing", "mean_f1")),
    ]
    for name, a, b in tests:
        p = wilx(a, b)
        r = abs(st.mean(a) - st.mean(b))
        out["wilcoxon"][name] = {"p": p, "mean_diff": st.mean(a) - st.mean(b)}
        print(f"{name:<44} Δ={st.mean(a)-st.mean(b):+.3f}  p={p:.4g}")

    (EXP / "v2_aggregated.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {EXP / 'v2_aggregated.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
