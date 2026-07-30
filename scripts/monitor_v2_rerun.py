#!/usr/bin/env python3
"""Monitor progress of the R0 v2 rerun (dropout ablation + baselines).

Usage:
    python scripts/monitor_v2_rerun.py            # one-shot status
    python scripts/monitor_v2_rerun.py --watch 60 # refresh every 60 s
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ABLATION = [
    ("cls_robust_fusion_v2_p00", "Ablation p=0.0"),
    ("cls_robust_fusion_v2_p10", "Ablation p=0.1"),
    ("cls_robust_fusion_v2_p20", "Ablation p=0.2"),
    ("cls_robust_fusion_v2_p30", "Ablation p=0.3"),
    ("cls_robust_fusion_v2_p50", "Ablation p=0.5"),
]
BASELINES = [
    (f"{prefix}_{model}_v2", f"{prefix} {model}")
    for prefix in ("cls", "reg")
    for model in ("eeg", "fnirs", "early_fusion", "two_tower",
                  "masked_early_fusion", "late_fusion")
]
EXPERIMENTS = ABLATION + BASELINES + [
    ("cls_transformer_fusion", "R1 transformer (p=0.0)"),
    ("cls_transformer_fusion_md02", "R1 transformer (p=0.2)"),
]
TOTAL_FOLDS = 32


def fold_stats(exp_dir: Path, name: str) -> tuple[int, float | None]:
    """Return (completed folds, latest fold mtime as epoch seconds)."""
    exp_path = exp_dir / name
    if not exp_path.is_dir():
        return 0, None
    done = 0
    latest = None
    for d in exp_path.glob("fold_*/"):
        if (d / "fold_results.json").exists():
            done += 1
        mtime = d.stat().st_mtime
        latest = mtime if latest is None else max(latest, mtime)
    summary = exp_path / "summary.json"
    if summary.exists():
        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
            done = max(done, len(data.get("fold_results", [])))
        except Exception:
            pass
    return done, latest


def runner_alive() -> bool:
    try:
        out = subprocess.run(
            ["pgrep", "-f", "evaluate.py"], capture_output=True, text=True
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


def render(exp_dir: Path) -> None:
    print(f"\n=== R0 v2 rerun status — {datetime.now():%Y-%m-%d %H:%M:%S} ===")
    print(f"{'Experiment':<28} {'Folds':>8} {'Progress':<23} Status")
    print("-" * 72)
    total_done = 0
    total_expected = len(EXPERIMENTS) * TOTAL_FOLDS
    active_seen = False
    eta_reference = None
    for name, label in EXPERIMENTS:
        done, latest = fold_stats(exp_dir, name)
        total_done += done
        filled = done * 20 // TOTAL_FOLDS
        bar = "█" * filled + "░" * (20 - filled)
        if done >= TOTAL_FOLDS:
            status = "done"
        elif done > 0 or (exp_dir / name).is_dir():
            status = "running" if not active_seen else "queued"
            if not active_seen:
                active_seen = True
                eta_reference = (done, latest)
        else:
            status = "pending"
        print(f"{label:<28} {done:>3}/{TOTAL_FOLDS}  [{bar}] {status}")
    print("-" * 72)
    pct = 100 * total_done / total_expected
    print(f"Overall: {total_done}/{total_expected} folds ({pct:.1f}%)")

    alive = runner_alive()
    print(f"Training process: {'RUNNING' if alive else 'not detected'}")
    if alive and eta_reference and eta_reference[0] >= 1 and eta_reference[1]:
        # Rough ETA: measure average seconds/fold from the active experiment's
        # fold mtimes, extrapolate remaining folds at that pace.
        name, label = next(
            (n, l) for n, l in EXPERIMENTS
            if 0 < fold_stats(exp_dir, n)[0] < TOTAL_FOLDS
        ) if eta_reference else (None, None)
        if name:
            mtimes = sorted(
                d.stat().st_mtime
                for d in (exp_dir / name).glob("fold_*/")
            )
            if len(mtimes) >= 2:
                per_fold = (mtimes[-1] - mtimes[0]) / (len(mtimes) - 1)
                remaining = total_expected - total_done
                eta = datetime.now() + timedelta(seconds=per_fold * remaining)
                print(f"Pace: ~{per_fold:.0f} s/fold on '{label}' -> "
                      f"ETA {eta:%H:%M} (rough, single experiment pace)")
    if not alive and total_done < total_expected:
        print("WARNING: no training process but experiments incomplete — "
              "check experiments/v2_ablation.log and v2_baselines.log")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", type=float, default=0,
                        help="Refresh interval in seconds (0 = one-shot)")
    args = parser.parse_args()
    exp_dir = Path(__file__).resolve().parent.parent / "experiments"

    if args.watch <= 0:
        render(exp_dir)
        return 0
    try:
        while True:
            render(exp_dir)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
