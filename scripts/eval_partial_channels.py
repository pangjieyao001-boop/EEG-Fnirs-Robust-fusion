#!/usr/bin/env python3
"""O1: partial channel-level missingness sensitivity (eval only, no retraining).

Reviewers' natural question: real-world degradation is often a few bad
channels rather than a whole modality. This script evaluates trained fold
checkpoints under random *channel-level* dropout within one modality at a
time (25% / 50% / 75% of channels zeroed), for four classifiers:

  - early fusion         (cls_early_fusion_v2)
  - masked early fusion  (cls_masked_early_fusion_v2)
  - late fusion          (cls_late_fusion_v2)
  - robust fusion gated  (cls_robust_fusion_v2)

Feature layout: EEG = 64 ch x 5 bands (channel k -> cols 5k..5k+4);
fNIRS = 51 ch x 9 stats (channel k -> cols 9k..9k+8). Dropping a channel
zeroes its whole feature group, matching the bad-channel masking used in
preprocessing.

Output: experiments/partial_channel_sensitivity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "models"))
from evaluate import load_subject, get_targets, build_model, evaluate_on_test  # noqa: E402
from train_utils import Standardizer  # noqa: E402

DATA = ROOT / "data" / "processed" / "refed_features_v1"
EXP = ROOT / "experiments"
DEVICE = torch.device("cpu")
SEED = 42

MODELS = {
    "early_fusion": ("cls_early_fusion_v2", "early_fusion", 0.2),
    "masked_early_fusion": ("cls_masked_early_fusion_v2", "masked_early_fusion", 0.2),
    "late_fusion": ("cls_late_fusion_v2", "late_fusion", 0.2),
    "robust_fusion": ("cls_robust_fusion_v2", "robust_fusion", 0.2),
}
RATES = [0.0, 0.25, 0.5, 0.75]
N_EEG_CH, N_EEG_BANDS = 64, 5
N_FNIRS_CH, N_FNIRS_STATS = 51, 9


def channel_mask(n_ch: int, group: int, rate: float, n_samples: int, seed: int) -> np.ndarray:
    """Per-sample random channel groups kept (1) or dropped (0), expanded to
    feature dimensions."""
    rng = np.random.default_rng(seed)
    keep = (rng.random((n_samples, n_ch)) >= rate).astype(np.float32)
    return np.repeat(keep, group, axis=1)


def main() -> int:
    subjects = list(range(1, 33))
    out: dict = {m: {"eeg_ch_drop": {}, "fnirs_ch_drop": {}} for m in MODELS}

    for label, (exp_name, model_name, dropout) in MODELS.items():
        exp_dir = EXP / exp_name
        per_scenario = {"eeg_ch_drop": {r: [] for r in RATES},
                        "fnirs_ch_drop": {r: [] for r in RATES}}
        for test_subject in subjects:
            fold_dir = exp_dir / f"fold_{test_subject:02d}"
            eeg_std = Standardizer.load(fold_dir / "eeg_std.npz")
            fnirs_std = Standardizer.load(fold_dir / "fnirs_std.npz")
            test = load_subject(DATA, test_subject)
            xe = eeg_std.transform(test["eeg"])
            xf = fnirs_std.transform(test["fnirs"])
            y_true = get_targets(test, "classification")
            y_raw = {"valence": test["valence_bin"], "arousal": test["arousal_bin"]}

            model = build_model(model_name, xe.shape[1], xf.shape[1], "classification",
                                modality_dropout=dropout)
            model.load_state_dict(torch.load(fold_dir / "model.pt", map_location=DEVICE))
            model = model.to(DEVICE).eval()

            n = len(xe)
            for r in RATES:
                em = channel_mask(N_EEG_CH, N_EEG_BANDS, r, n, SEED + test_subject)
                res = evaluate_on_test(model, xe * em, xf, y_true, y_raw, 0.0, 0.0,
                                       "classification", DEVICE, SEED)
                per_scenario["eeg_ch_drop"][r].append(res["mean_f1"])

                fm2 = channel_mask(N_FNIRS_CH, N_FNIRS_STATS, r, n, SEED + 1000 + test_subject)
                res2 = evaluate_on_test(model, xe, xf * fm2, y_true, y_raw, 0.0, 0.0,
                                        "classification", DEVICE, SEED)
                per_scenario["fnirs_ch_drop"][r].append(res2["mean_f1"])
        for side in per_scenario:
            for r in RATES:
                vals = per_scenario[side][r]
                out[label][side][str(r)] = {
                    "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
                    "folds": [float(v) for v in vals],
                }
        print(f"{label} done")

    (EXP / "partial_channel_sensitivity.json").write_text(json.dumps(out, indent=2))
    print(f"saved -> {EXP / 'partial_channel_sensitivity.json'}")
    for label in MODELS:
        for side in ("eeg_ch_drop", "fnirs_ch_drop"):
            row = " | ".join(f"p={r}: {out[label][side][str(r)]['mean']:.3f}" for r in RATES)
            print(f"{label:20s} {side}: {row}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
