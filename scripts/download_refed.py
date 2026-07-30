#!/usr/bin/env python3
"""Download the REFED dataset from Hugging Face.

REFED: Real-Time Labeled EEG-fNIRS Emotion Dataset (NeurIPS 2025 D&B Track).
Repo: https://huggingface.co/datasets/REFED2025/REFED-dataset
License: CC BY-NC-SA 4.0 (non-commercial research use).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "raw" / "refed"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print("huggingface_hub is not installed. Please run: uv pip install huggingface_hub", file=sys.stderr)
        raise SystemExit(1) from exc

    repo_id = "REFED2025/REFED-dataset"
    token = os.getenv("HF_TOKEN")  # public dataset, token optional

    print(f"Downloading REFED from {repo_id} to {out_dir} ...")
    print("This may take a while (raw data ~30 GB).")

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(out_dir),
        token=token,
        max_workers=8,
    )

    print("Download complete.")
    print(f"Contents: {list(out_dir.iterdir())[:10]} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
