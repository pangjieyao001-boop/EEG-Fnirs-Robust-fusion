#!/usr/bin/env python3
"""Benchmark model size and inference latency."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from networks import MultimodalFusionModel


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> int:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    model = MultimodalFusionModel(
        eeg_dim=320, fnirs_dim=459, hidden_dim=128, latent_dim=64,
        output_dim=2, modality_dropout=0.0, dropout=0.3,
    ).to(device)
    model.eval()

    n_params = count_parameters(model)
    print(f"Trainable parameters: {n_params:,} ({n_params / 1e3:.1f}k)")

    # Simulate test set size: ~1490 windows per subject, batch 512
    batch_size = 512
    n_samples = 1490
    x_eeg = torch.randn(batch_size, 320, device=device)
    x_fnirs = torch.randn(batch_size, 459, device=device)

    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_eeg, x_fnirs)

    # Time single batch
    n_runs = 100
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(x_eeg, x_fnirs)
    end = time.perf_counter()
    avg_batch_ms = (end - start) / n_runs * 1000
    avg_window_us = avg_batch_ms / batch_size * 1000
    print(f"Average batch inference ({batch_size} windows): {avg_batch_ms:.2f} ms")
    print(f"Average per-window inference: {avg_window_us:.1f} µs")

    # Estimate full-subject throughput
    full_subject_ms = avg_batch_ms * np.ceil(n_samples / batch_size)
    print(f"Estimated per-subject inference time: {full_subject_ms:.1f} ms")

    return 0


if __name__ == "__main__":
    sys.exit(main())
