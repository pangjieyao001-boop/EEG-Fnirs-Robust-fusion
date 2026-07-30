#!/usr/bin/env python3
"""Monitor progress of Phase 2 experiments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXPERIMENTS = [
    ("cls_two_tower", "Two-tower (no dropout) / cls"),
    ("cls_masked_early_fusion", "Masked early fusion / cls"),
    ("cls_late_fusion", "Late fusion / cls"),
    ("reg_two_tower", "Two-tower (no dropout) / reg"),
    ("reg_masked_early_fusion", "Masked early fusion / reg"),
    ("reg_late_fusion", "Late fusion / reg"),
    ("cls_robust_fusion_p00", "Robust fusion p=0.0 / cls"),
    ("cls_robust_fusion_p10", "Robust fusion p=0.1 / cls"),
    ("cls_robust_fusion_p20", "Robust fusion p=0.2 / cls"),
    ("cls_robust_fusion_p30", "Robust fusion p=0.3 / cls"),
    ("cls_robust_fusion_p50", "Robust fusion p=0.5 / cls"),
]
TOTAL_FOLDS = 32


def count_folds(exp_dir: Path, name: str) -> int:
    exp_path = exp_dir / name
    # Count completed fold directories (model checkpoints are saved per fold)
    fold_dirs = [d for d in exp_path.glob("fold_*/") if d.is_dir()]
    completed = len(fold_dirs)
    summary = exp_path / "summary.json"
    if summary.exists():
        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
            completed = max(completed, len(data.get("fold_results", [])))
        except Exception:
            pass
    return completed


def main() -> int:
    exp_dir = Path(__file__).resolve().parent.parent / "experiments"
    print(f"Monitoring Phase 2 experiments under: {exp_dir}\n")
    print(f"{'Experiment':<40} {'Folds':>7} {'Progress':>12}")
    print("-" * 62)
    total_done = 0
    total_expected = len(EXPERIMENTS) * TOTAL_FOLDS
    for name, label in EXPERIMENTS:
        done = count_folds(exp_dir, name)
        total_done += done
        bar = "█" * (done * 20 // TOTAL_FOLDS) + "░" * (20 - done * 20 // TOTAL_FOLDS)
        print(f"{label:<40} {done:>3}/{TOTAL_FOLDS}  [{bar}]")
    print("-" * 62)
    print(f"Overall progress: {total_done}/{total_expected} folds "
          f"({100*total_done/total_expected:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
