#!/usr/bin/env python3
"""Monitor the progress of LOSO experiments."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent / "experiments"
EXPECTED_FOLDS = 32


def screen_status() -> str:
    try:
        proc = subprocess.run(["screen", "-ls"], capture_output=True, text=True)
        out = proc.stdout + proc.stderr
        if "refed_experiments" in out:
            return "running (screen: refed_experiments)"
        return "not running"
    except Exception as exc:
        return f"unknown ({exc})"


def experiment_status(exp_dir: Path) -> dict:
    summary_path = exp_dir / "summary.json"
    folds = sorted(exp_dir.glob("fold_*"))
    n_folds = len(folds)
    status = {
        "name": exp_dir.name,
        "folds": n_folds,
        "complete": n_folds == EXPECTED_FOLDS and summary_path.exists(),
    }
    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            agg = summary.get("aggregated", {})
            full = agg.get("both_available", {})
            if "mean_f1" in full:
                status["metric"] = f"F1={full['mean_f1']:.3f}"
            elif "mean_ccc" in full:
                status["metric"] = f"CCC={full['mean_ccc']:.3f}"
            else:
                status["metric"] = "-"
        except Exception as exc:
            status["metric"] = f"error: {exc}"
    else:
        status["metric"] = "-"
    return status


def main() -> int:
    print(f"Experiment monitor [{os.popen('date -Iseconds').read().strip()}]")
    print(f"Screen session: {screen_status()}")
    print()

    if not EXP_ROOT.exists():
        print(f"Experiments directory not found: {EXP_ROOT}")
        return 0

    experiments = [d for d in EXP_ROOT.iterdir() if d.is_dir() and d.name.startswith(("cls_", "reg_"))]
    experiments.sort(key=lambda d: d.name)

    if not experiments:
        print("No experiment directories found yet (cls_* or reg_*).")
        return 0

    print(f"{'Experiment':<25} {'Folds':>6} {'Status':>10} {'Metric':>15}")
    print("-" * 60)
    total_folds = 0
    for exp in experiments:
        st = experiment_status(exp)
        mark = "DONE" if st["complete"] else "RUNNING" if st["folds"] > 0 else "PENDING"
        print(f"{st['name']:<25} {st['folds']:>6}/{EXPECTED_FOLDS} {mark:>10} {st['metric']:>15}")
        total_folds += st["folds"]

    print("-" * 60)
    print(f"Total folds completed: {total_folds} / {len(experiments) * EXPECTED_FOLDS}")

    # Show tail of main log if available
    main_log = EXP_ROOT / "run_experiments.log"
    if main_log.exists():
        print()
        print(f"--- tail of {main_log} ---")
        with open(main_log, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
            print("".join(lines[-20:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
