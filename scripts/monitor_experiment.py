#!/usr/bin/env python3
"""Monitor the progress of a running LOSO experiment.

Examples
--------
# Monitor the gated classification run
python scripts/monitor_experiment.py experiments/cls_robust_fusion_v2

# Monitor a run and tail the last 20 log lines
python scripts/monitor_experiment.py experiments/reg_robust_fusion_v2 --log /tmp/reg_robust_fusion_v2.log --tail 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor LOSO experiment progress")
    parser.add_argument("exp_dir", type=Path, help="Experiment output directory")
    parser.add_argument("--log", type=Path, default=None, help="Optional log file to tail")
    parser.add_argument("--tail", type=int, default=20, help="Number of log lines to show")
    parser.add_argument("--watch", action="store_true", help="Keep refreshing every 10 seconds")
    return parser.parse_args()


def load_summary(exp_dir: Path) -> dict | None:
    path = exp_dir / "summary.json"
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return None


def tail_log(log_path: Path, n: int) -> str:
    if not log_path or not log_path.exists():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        return "\n".join(lines[-n:])
    except Exception as exc:
        return f"[Could not read log: {exc}]"


def print_status(exp_dir: Path, log_path: Path | None, tail_n: int) -> None:
    print(f"Experiment: {exp_dir}")
    print("-" * 60)

    summary = load_summary(exp_dir)
    if summary is None:
        print("Status: no summary.json yet (run not started or in very early stage)")
    else:
        folds = summary.get("fold_results", [])
        total = summary.get("n_folds", len(folds))
        print(f"Folds completed: {len(folds)} / {total}")

        if folds:
            # Show per-fold mean F1 or CCC for key scenarios
            scenarios = ["both_available", "eeg_missing", "fnirs_missing"]
            task = "regression" if "mean_ccc" in folds[0].get("scenarios", {}).get("both_available", {}) else "classification"
            print(f"Detected task: {task}")
            for sc in scenarios:
                vals = []
                for fr in folds:
                    m = fr["scenarios"].get(sc, {})
                    if task == "classification":
                        vals.append(m.get("mean_f1"))
                    else:
                        vals.append(m.get("mean_ccc"))
                import numpy as np

                clean = [v for v in vals if v is not None]
                if clean:
                    print(f"  {sc:20s}: {np.mean(clean):.3f} ± {np.std(clean):.3f}")

    if log_path:
        print("-" * 60)
        print(f"Last {tail_n} lines of {log_path}:")
        print(tail_log(log_path, tail_n))


def main() -> int:
    args = get_args()
    if args.watch:
        try:
            while True:
                print_status(args.exp_dir, args.log, args.tail)
                print("\n" + "=" * 60 + "\n")
                time.sleep(10)
        except KeyboardInterrupt:
            print("\nMonitoring stopped.")
            return 0
    else:
        print_status(args.exp_dir, args.log, args.tail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
