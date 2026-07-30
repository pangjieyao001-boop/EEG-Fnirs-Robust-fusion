#!/usr/bin/env python3
"""Monitor the R2 seed-sensitivity LOSO runs (gated robust fusion, seeds 43/44).

Usage:
    python scripts/monitor_r2_seeds.py             # one-shot status
    python scripts/monitor_r2_seeds.py --watch 300 # refresh every 300 s
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent / "experiments"

EXPERIMENTS = [
    ("cls_robust_fusion_v2",     "seed 42 (main)", "cls_robust_fusion_v2 --model"),
    ("cls_robust_fusion_v2_s43", "seed 43",        "cls_robust_fusion_v2_s43"),
    ("cls_robust_fusion_v2_s44", "seed 44",        "cls_robust_fusion_v2_s44"),
]
TOTAL_FOLDS = 32


def fold_info(exp_dir: Path) -> tuple[int, list[float]]:
    if not exp_dir.is_dir():
        return 0, []
    mtimes = []
    done = 0
    for d in exp_dir.glob("fold_*/"):
        if (d / "fold_results.json").exists():
            done += 1
            mtimes.append((d / "fold_results.json").stat().st_mtime)
    return done, sorted(mtimes)


def alive(pattern: str) -> bool:
    try:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
        return bool(out.stdout.strip())
    except Exception:
        return False


def seed_summary(exp_dir: Path) -> str:
    """Mean Macro F1 across completed folds: both / fnirs_miss (headline pair)."""
    vals_both, vals_fn = [], []
    for f in sorted(exp_dir.glob("fold_*/fold_results.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            vals_both.append(d["scenarios"]["both_available"]["mean_f1"])
            vals_fn.append(d["scenarios"]["fnirs_missing"]["mean_f1"])
        except Exception:
            pass
    if not vals_both:
        return "-"
    import statistics as st
    return (f"both {st.mean(vals_both):.3f} | fnirs_miss {st.mean(vals_fn):.3f} "
            f"(n={len(vals_both)})")


def render() -> None:
    print(f"\n=== R2 seed-sensitivity status — {datetime.now():%Y-%m-%d %H:%M:%S} ===")
    for name, label, pattern in EXPERIMENTS:
        exp_dir = EXP / name
        done, mtimes = fold_info(exp_dir)
        filled = done * 20 // TOTAL_FOLDS
        bar = "█" * filled + "░" * (20 - filled)
        if done >= TOTAL_FOLDS:
            status = "done"
        elif alive(pattern):
            status = "running"
        elif done > 0:
            status = "STOPPED (process gone, folds incomplete!)"
        else:
            status = "pending"
        print(f"{label:<16} {done:>2}/{TOTAL_FOLDS} [{bar}] {status}")
        if done > 0:
            line = f"{'':<16} headline so far: {seed_summary(exp_dir)}"
            if len(mtimes) >= 2 and done < TOTAL_FOLDS:
                pace = (mtimes[-1] - mtimes[0]) / (len(mtimes) - 1)
                eta = datetime.now() + timedelta(seconds=pace * (TOTAL_FOLDS - done))
                line += f" | pace ~{pace/60:.0f} min/fold, ETA {eta:%H:%M}"
            print(line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", type=float, default=0,
                        help="Refresh interval in seconds (0 = one-shot)")
    args = parser.parse_args()
    if args.watch <= 0:
        render()
        return 0
    try:
        while True:
            render()
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
