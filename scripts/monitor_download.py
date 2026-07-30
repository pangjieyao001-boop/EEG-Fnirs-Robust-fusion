#!/usr/bin/env python3
"""Monitor REFED download progress."""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


def get_dir_size(path: Path) -> tuple[int, float]:
    """Return (bytes, gb)."""
    total = 0
    for entry in os.scandir(path):
        if entry.is_file(follow_symlinks=False):
            total += entry.stat(follow_symlinks=False).st_size
        elif entry.is_dir(follow_symlinks=False):
            total += get_dir_size(Path(entry.path))[0]
    return total, total / (1024**3)


def count_files(path: Path) -> int:
    n = 0
    for entry in os.scandir(path):
        if entry.is_file(follow_symlinks=False):
            n += 1
        elif entry.is_dir(follow_symlinks=False):
            n += count_files(Path(entry.path))
    return n


def main() -> int:
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw" / "refed"
    if not raw_dir.exists():
        print(f"{raw_dir} does not exist yet.")
        return 0

    total_bytes, total_gb = get_dir_size(raw_dir)
    n_files = count_files(raw_dir)

    # REFED raw size is approximately 30 GB based on dataset documentation.
    estimated_total_gb = 30.0
    pct = min(100.0, total_gb / estimated_total_gb * 100)

    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
    print(f"  Directory: {raw_dir}")
    print(f"  Files:     {n_files}")
    print(f"  Size:      {total_gb:.2f} GB ({total_bytes:,} bytes)")
    print(f"  Progress:  {pct:.1f}% (estimate based on {estimated_total_gb} GB total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
