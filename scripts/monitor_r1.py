#!/usr/bin/env python3
"""Monitor the R1 cross-modal transformer LOSO experiments.

Usage:
    python scripts/monitor_r1.py             # one-shot status
    python scripts/monitor_r1.py --watch 300 # refresh every 300 s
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
    # (dir name, label, pgrep pattern to check liveness; pattern must not
    # start with "--" or pgrep treats it as an option)
    ("cls_transformer_fusion", "Transformer (p=0.0)", "cls_transformer_fusion --model"),
    ("cls_transformer_fusion_md02", "Transformer (p=0.2)", "cls_transformer_fusion_md02"),
]
TOTAL_FOLDS = 32


def fold_info(exp_dir: Path) -> tuple[int, list[float]]:
    """Return (completed folds, sorted fold mtimes)."""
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


def latest_metrics(exp_dir: Path) -> str:
    """Macro F1 of the newest completed fold (both / eeg_miss / fnirs_miss)."""
    folds = sorted(exp_dir.glob("fold_*/fold_results.json"))
    if not folds:
        return "-"
    try:
        d = json.loads(folds[-1].read_text(encoding="utf-8"))
        s = d["scenarios"]
        return (f"S{d['test_subject']:02d}: both {s['both_available']['mean_f1']:.3f} | "
                f"eeg_miss {s['eeg_missing']['mean_f1']:.3f} | "
                f"fnirs_miss {s['fnirs_missing']['mean_f1']:.3f}")
    except Exception:
        return "-"


def render() -> None:
    print(f"\n=== R1 transformer status — {datetime.now():%Y-%m-%d %H:%M:%S} ===")
    total_done = 0
    for name, label, pattern in EXPERIMENTS:
        exp_dir = EXP / name
        done, mtimes = fold_info(exp_dir)
        total_done += done
        filled = done * 20 // TOTAL_FOLDS
        bar = "█" * filled + "░" * (20 - filled)
        running = alive(pattern)
        if done >= TOTAL_FOLDS:
            status = "done"
        elif running:
            status = "running"
        elif done > 0:
            status = "STOPPED (process gone, folds incomplete!)"
        else:
            status = "pending"
        print(f"{label:<22} {done:>2}/{TOTAL_FOLDS} [{bar}] {status}")
        if mtimes:
            if len(mtimes) >= 2:
                pace = (mtimes[-1] - mtimes[0]) / (len(mtimes) - 1)
                remaining = TOTAL_FOLDS - done
                eta = datetime.now() + timedelta(seconds=pace * remaining)
                print(f"{'':<22} pace ~{pace/60:.0f} min/fold, ETA {eta:%m-%d %H:%M} | last: {latest_metrics(exp_dir)}")
            else:
                print(f"{'':<22} 1 fold done | last: {latest_metrics(exp_dir)}")
    print(f"Overall: {total_done}/{len(EXPERIMENTS) * TOTAL_FOLDS} folds")
    print("(archived bs256 runs live in experiments/_archive_cls_transformer_fusion*_bs256)")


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
