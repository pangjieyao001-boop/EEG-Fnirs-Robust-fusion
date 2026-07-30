#!/usr/bin/env python3
"""Monitor the progress of a running LOSO experiment."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor LOSO experiment progress")
    parser.add_argument("--exp-dir", type=Path, required=True, help="Experiment directory")
    parser.add_argument("--watch", action="store_true", help="Keep watching until completion")
    parser.add_argument("--interval", type=int, default=30, help="Refresh interval in seconds")
    return parser.parse_args()


def count_folds(exp_dir: Path) -> int:
    if not exp_dir.exists():
        return 0
    return sum(1 for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith("fold_"))


def latest_metric(exp_dir: Path) -> dict | None:
    """Return the most recently modified fold's main metric."""
    fold_dirs = sorted(
        [d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith("fold_")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not fold_dirs:
        return None
    latest = fold_dirs[0]
    result_path = latest / "fold_results.json"
    if not result_path.exists():
        return None
    try:
        data = json.loads(result_path.read_text())
        scenarios = data.get("scenarios", {})
        both = scenarios.get("both_available", {})
        return {
            "fold": latest.name,
            "mean_f1": both.get("mean_f1"),
            "mean_ccc": both.get("mean_ccc"),
        }
    except Exception:
        return None


def print_status(exp_dir: Path) -> None:
    n = count_folds(exp_dir)
    print(f"\r{time.strftime('%H:%M:%S')}  {exp_dir.name}: {n:2d}/32 folds completed", end="")
    metric = latest_metric(exp_dir)
    if metric:
        key = "mean_f1" if metric["mean_f1"] is not None else "mean_ccc"
        val = metric[key]
        print(f"  (latest {metric['fold']}: {key}={val:.3f})", end="")
    sys.stdout.flush()


def main() -> int:
    args = parse_args()
    exp_dir = args.exp_dir

    if args.watch:
        print(f"Watching {exp_dir} ...")
        try:
            while True:
                print_status(exp_dir)
                if count_folds(exp_dir) >= 32:
                    print("\nAll folds completed.")
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped watching.")
    else:
        print_status(exp_dir)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
