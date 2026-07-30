#!/usr/bin/env python3
"""Create a small synthetic REFED-like dataset for pipeline debugging."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

EEG_DIM = 320  # 64 channels * 5 bands
FNIRS_DIM = 459  # 3 types * 51 channels * 3 stats


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "data" / "processed" / "refed_synthetic")
    parser.add_argument("--n-subjects", type=int, default=8)
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Shared ground-truth weights so valence/arousal are predictable
    w_val = rng.normal(0, 1.0, EEG_DIM + FNIRS_DIM).astype(np.float32)
    w_aro = rng.normal(0, 1.0, EEG_DIM + FNIRS_DIM).astype(np.float32)

    for sub in range(1, args.n_subjects + 1):
        n = args.n_samples
        eeg = rng.normal(0, 1.0, (n, EEG_DIM)).astype(np.float32)
        fnirs = rng.normal(0, 1.0, (n, FNIRS_DIM)).astype(np.float32)
        x = np.concatenate([eeg, fnirs], axis=1)

        # Subject-specific shift to mimic domain shift
        shift = rng.normal(0, 0.5, EEG_DIM + FNIRS_DIM).astype(np.float32)
        z_val = x @ (w_val + shift) + rng.normal(0, 1.0, n)
        z_aro = x @ (w_aro + shift) + rng.normal(0, 1.0, n)

        # Scale to 0-255 like SAM joystick values
        def to_sam(z):
            z = (z - z.mean()) / (z.std() + 1e-8)
            return np.clip(z * 40 + 128, 0, 255).astype(np.float32)

        valence = to_sam(z_val)
        arousal = to_sam(z_aro)

        valence_bin = (valence > 128).astype(np.int64)
        arousal_bin = (arousal > 128).astype(np.int64)

        np.savez(
            args.output_dir / f"subject_{sub:02d}.npz",
            eeg=eeg,
            fnirs=fnirs,
            valence=valence,
            arousal=arousal,
            valence_bin=valence_bin,
            arousal_bin=arousal_bin,
            video_id=np.ones(n, dtype=np.int64),
            subject_id=np.full(n, sub, dtype=np.int64),
        )
        print(f"Subject {sub:02d}: {n} samples")

    with open(args.output_dir / "config.json", "w", encoding="utf-8") as f:
        f.write('{"note":"synthetic data for debugging"}\n')
    print(f"Saved synthetic data to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
