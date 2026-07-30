#!/usr/bin/env python3
"""Reconstruction-imputation baseline (R1 supplement).

Classic missing-modality strategy: train a small generator that reconstructs
the missing modality's features from the observed one, then run the standard
early-fusion MLP on the reconstructed input.

Note: zero-masking after standardisation is exactly mean imputation, so the
existing early-fusion row already covers the zero/mean-imputation family;
this script covers the *reconstruction* family.

Per LOSO fold:
  1. Load the trained early-fusion model + standardisers from
     experiments/cls_early_fusion_v2/fold_XX/.
  2. Train two generators on the training subjects (standardised features):
     G_f: EEG -> fNIRS and G_e: fNIRS -> EEG (2-layer MLP, hidden 512).
  3. Evaluate the early-fusion classifier with the missing modality replaced
     by its reconstruction (both scenarios) plus full-modality reference.

Output: experiments/cls_early_fusion_recon/summary.json (same schema as
evaluate.py) so downstream aggregation is uniform.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "models"))
from evaluate import load_subject, get_targets, evaluate_on_test  # noqa: E402
from train_utils import Standardizer, set_seed  # noqa: E402

DATA = ROOT / "data" / "processed" / "refed_features_v1"
SRC = ROOT / "experiments" / "cls_early_fusion_v2"
OUT = ROOT / "experiments" / "cls_early_fusion_recon"
SEED = 42
GEN_EPOCHS = 30
GEN_HIDDEN = 512
DEVICE = torch.device("cpu")


def make_generator(in_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, GEN_HIDDEN), nn.ReLU(),
        nn.Linear(GEN_HIDDEN, out_dim),
    )


def train_generator(x_in: np.ndarray, x_out: np.ndarray) -> nn.Module:
    gen = make_generator(x_in.shape[1], x_out.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(gen.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.MSELoss()
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(x_in).float(), torch.from_numpy(x_out).float())
    loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    gen.train()
    for _ in range(GEN_EPOCHS):
        for xi, xo in loader:
            opt.zero_grad()
            loss = crit(gen(xi.to(DEVICE)), xo.to(DEVICE))
            loss.backward()
            opt.step()
    gen.eval()
    return gen


class ReconWrapper(nn.Module):
    """Early-fusion classifier whose fNIRS/EEG input is replaced by the
    reconstruction from the other modality when that modality is masked."""

    def __init__(self, clf: nn.Module, gen_f: nn.Module, gen_e: nn.Module):
        super().__init__()
        self.clf = clf
        self.gen_f = gen_f  # eeg -> fnirs
        self.gen_e = gen_e  # fnirs -> eeg

    def forward(self, eeg, fnirs, eeg_mask=None, fnirs_mask=None):
        with torch.no_grad():
            if fnirs_mask is not None:
                fnirs = fnirs * fnirs_mask + self.gen_f(eeg) * (1 - fnirs_mask)
            if eeg_mask is not None:
                eeg = eeg * eeg_mask + self.gen_e(fnirs) * (1 - eeg_mask)
        return self.clf(eeg, fnirs)


def main() -> int:
    set_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    subjects = list(range(1, 33))
    fold_results = []
    t_start = time.time()

    for test_subject in subjects:
        fold_dir = SRC / f"fold_{test_subject:02d}"
        out_fold = OUT / f"fold_{test_subject:02d}"
        result_path = out_fold / "fold_results.json"
        if result_path.exists():
            fold_results.append(json.loads(result_path.read_text()))
            print(f"fold {test_subject:02d}: resume")
            continue

        train_subjects = [s for s in subjects if s != test_subject]
        eeg_std = Standardizer.load(fold_dir / "eeg_std.npz")
        fnirs_std = Standardizer.load(fold_dir / "fnirs_std.npz")

        xe_train = np.concatenate([eeg_std.transform(load_subject(DATA, s)["eeg"]) for s in train_subjects])
        xf_train = np.concatenate([fnirs_std.transform(load_subject(DATA, s)["fnirs"]) for s in train_subjects])

        gen_f = train_generator(xe_train, xf_train)
        gen_e = train_generator(xf_train, xe_train)

        test = load_subject(DATA, test_subject)
        xe_t = eeg_std.transform(test["eeg"])
        xf_t = fnirs_std.transform(test["fnirs"])
        y_true = get_targets(test, "classification")
        y_raw = {"valence": test["valence_bin"], "arousal": test["arousal_bin"]}

        eeg_dim, fnirs_dim = xe_t.shape[1], xf_t.shape[1]
        from networks import EarlyFusionMLP
        clf = EarlyFusionMLP(eeg_dim, fnirs_dim, output_dim=2)
        clf.load_state_dict(torch.load(fold_dir / "model.pt", map_location=DEVICE))
        clf = clf.to(DEVICE).eval()
        model = ReconWrapper(clf, gen_f, gen_e).to(DEVICE).eval()

        scenarios = {
            "both_available": (0.0, 0.0),
            "eeg_missing": (1.0, 0.0),
            "fnirs_missing": (0.0, 1.0),
        }
        fold_scn = {}
        for scn, (pe, pf) in scenarios.items():
            res = evaluate_on_test(model, xe_t, xf_t, y_true, y_raw, pe, pf,
                                   "classification", DEVICE, seed=SEED + test_subject)
            fold_scn[scn] = res
            print(f"fold {test_subject:02d} {scn}: {res['mean_f1']:.3f}")

        out_fold.mkdir(parents=True, exist_ok=True)
        fold_data = {"test_subject": test_subject, "scenarios": fold_scn, "history": {}}
        result_path.write_text(json.dumps(fold_data, indent=2))
        fold_results.append(fold_data)

    n_params = sum(p.numel() for p in make_generator(320, 459).parameters())
    summary = {
        "args": {"model": "early_fusion+reconstruction", "gen_hidden": GEN_HIDDEN,
                 "gen_epochs": GEN_EPOCHS, "gen_params_per_direction": n_params,
                 "seed": SEED},
        "fold_results": fold_results,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"generator params per direction: {n_params}")
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {OUT / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
