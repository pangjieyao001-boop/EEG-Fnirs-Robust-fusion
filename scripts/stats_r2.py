#!/usr/bin/env python3
"""R2 statistics package: majority-class baseline, Holm correction, effect sizes.

Part A (no training): majority-class / mean-predictor baseline per LOSO fold,
computed from the preprocessed features (majority determined on TRAIN folds).
Part B: Wilcoxon signed-rank tests with Holm correction and effect size
r = Z/sqrt(N) for the paper's key comparison families.

Outputs a printed report and experiments/r2_stats.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "refed_features_v1"
EXP = ROOT / "experiments"

CLS_MODELS = {
    "EEG-only": "cls_eeg_v2",
    "fNIRS-only": "cls_fnirs_v2",
    "Early fusion": "cls_early_fusion_v2",
    "Two-tower (no dropout)": "cls_two_tower_v2",
    "Masked early fusion": "cls_masked_early_fusion_v2",
    "Late fusion": "cls_late_fusion_v2",
    "Robust fusion (concat)": "cls_robust_fusion_concat",
    "Robust fusion (gated)": "cls_robust_fusion_v2",
}


def macro_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for cls in (0, 1):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def part_a() -> dict:
    """Majority-class (cls) and train-mean (reg) baseline per fold."""
    subjects = sorted(DATA.glob("subject_*.npz"))
    cls_f1, reg_ccc_mae = [], []
    for i, test_path in enumerate(subjects):
        test = np.load(test_path)
        train = [np.load(p) for j, p in enumerate(subjects) if j != i]
        y_val = np.concatenate([t["valence_bin"] for t in train])
        y_aro = np.concatenate([t["arousal_bin"] for t in train])
        f1 = np.mean([
            macro_f1_binary(test["valence_bin"], np.full_like(test["valence_bin"], int(np.mean(y_val) >= 0.5))),
            macro_f1_binary(test["arousal_bin"], np.full_like(test["arousal_bin"], int(np.mean(y_aro) >= 0.5))),
        ])
        cls_f1.append(f1)
        v_train_mean = np.mean(np.concatenate([t["valence"] for t in train]))
        a_train_mean = np.mean(np.concatenate([t["arousal"] for t in train]))
        mae = np.mean([
            np.mean(np.abs(test["valence"] - v_train_mean)),
            np.mean(np.abs(test["arousal"] - a_train_mean)),
        ])
        reg_ccc_mae.append(mae)
    return {
        "majority_macro_f1": {"mean": float(np.mean(cls_f1)), "std": float(np.std(cls_f1, ddof=1))},
        "mean_predictor_mae": {"mean": float(np.mean(reg_ccc_mae)), "std": float(np.std(reg_ccc_mae, ddof=1))},
        "mean_predictor_ccc": {"mean": 0.0, "std": 0.0},
        "majority_auc": {"mean": 0.5, "std": 0.0},
    }


def load_folds(name: str) -> list[dict]:
    d = json.loads((EXP / name / "summary.json").read_text(encoding="utf-8"))
    return d["fold_results"]


def vals(fr: list[dict], scn: str, metric: str = "mean_f1") -> list[float]:
    return [f["scenarios"][scn][metric] for f in fr]


def wilx_r(a: list[float], b: list[float]) -> tuple[float, float]:
    """Wilcoxon p (exact/asymptotic auto) and effect size r = Z/sqrt(N)."""
    a, b = np.asarray(a), np.asarray(b)
    diff = a - b
    n = int(np.sum(diff != 0))
    if n == 0:
        return 1.0, 0.0
    res = wilcoxon(a, b, method="approx")
    z = float(res.zstatistic) if hasattr(res, "zstatistic") else float(norm.isf(res.pvalue / 2))
    return float(res.pvalue), abs(z) / np.sqrt(n)


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return [float(p) for p in adj]


def part_b() -> dict:
    families = {}
    # Family 1: fNIRS-missing Macro F1, robust alternatives vs early fusion
    early = vals(load_folds(CLS_MODELS["Early fusion"]), "fnirs_missing")
    fam1_names = ["Masked early fusion", "Late fusion", "Robust fusion (concat)", "Robust fusion (gated)"]
    raw, rs, diffs = [], [], []
    for name in fam1_names:
        a = vals(load_folds(CLS_MODELS[name]), "fnirs_missing")
        p, r = wilx_r(a, early)
        raw.append(p)
        rs.append(r)
        diffs.append(float(np.mean(a) - np.mean(early)))
    adj = holm(raw)
    families["fnirs_missing_vs_early_fusion"] = {
        name: {"diff": d, "p_raw": p, "p_holm": pa, "r": r}
        for name, d, p, pa, r in zip(fam1_names, diffs, raw, adj, rs)
    }

    # Family 2: full-modality Macro F1, gated vs key baselines
    gated = vals(load_folds(CLS_MODELS["Robust fusion (gated)"]), "both_available")
    fam2_names = ["Early fusion", "Late fusion", "Robust fusion (concat)", "Two-tower (no dropout)"]
    raw, rs, diffs = [], [], []
    for name in fam2_names:
        b = vals(load_folds(CLS_MODELS[name]), "both_available")
        p, r = wilx_r(gated, b)
        raw.append(p)
        rs.append(r)
        diffs.append(float(np.mean(gated) - np.mean(b)))
    adj = holm(raw)
    families["full_modality_gated_vs_baselines"] = {
        name: {"diff": d, "p_raw": p, "p_holm": pa, "r": r}
        for name, d, p, pa, r in zip(fam2_names, diffs, raw, adj, rs)
    }

    # Family 3: fNIRS-missing gated vs two-tower (the mechanism claim)
    tt = vals(load_folds(CLS_MODELS["Two-tower (no dropout)"]), "fnirs_missing")
    p, r = wilx_r(vals(load_folds(CLS_MODELS["Robust fusion (gated)"]), "fnirs_missing"), tt)
    families["fnirs_missing_gated_vs_two_tower"] = {
        "Robust fusion (gated)": {"diff": float(np.mean(vals(load_folds(CLS_MODELS['Robust fusion (gated)']), 'fnirs_missing')) - np.mean(tt)),
                                  "p_raw": p, "p_holm": p, "r": r}
    }
    return families


def main() -> int:
    out = {}
    print("=" * 78)
    print("PART A: majority-class / mean-predictor baseline (32 LOSO folds)")
    print("=" * 78)
    a = part_a()
    out["baseline"] = a
    print(f"Majority-class Macro F1 : {a['majority_macro_f1']['mean']:.3f} ± {a['majority_macro_f1']['std']:.3f}")
    print(f"Majority-class AUC      : 0.500 (by construction)")
    print(f"Mean-predictor CCC      : 0.000 (by construction)")
    print(f"Mean-predictor MAE      : {a['mean_predictor_mae']['mean']:.1f} ± {a['mean_predictor_mae']['std']:.1f} SAM units")

    print()
    print("=" * 78)
    print("PART B: Wilcoxon + Holm correction + effect size r = Z/√N")
    print("=" * 78)
    fams = part_b()
    out["families"] = fams
    for fam, rows in fams.items():
        print(f"\n[{fam}]")
        for name, r in rows.items():
            print(f"  {name:<26} Δ={r['diff']:+.3f}  p_raw={r['p_raw']:.3g}  "
                  f"p_holm={r['p_holm']:.3g}  r={r['r']:.2f}")

    (EXP / "r2_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {EXP / 'r2_stats.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
