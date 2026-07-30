#!/usr/bin/env python3
"""LOSO evaluation and missing-modality robustness experiments."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from networks import (
    CrossModalTransformerFusion,
    EarlyFusionMLP,
    LateFusionMLP,
    MaskedEarlyFusionMLP,
    MultimodalFusionModel,
    UnimodalMLP,
)
from train_utils import (
    Standardizer,
    classification_metrics,
    get_device,
    make_loaders,
    regression_metrics,
    set_seed,
    train_model,
)


class UnimodalWrapper(nn.Module):
    """Wrap a unimodal MLP so it accepts (eeg, fnirs) inputs."""

    def __init__(self, model: nn.Module, modality: str):
        super().__init__()
        self.model = model
        self.modality = modality

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        eeg_mask: torch.Tensor | None = None,
        fnirs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.modality == "eeg":
            x = eeg
            if eeg_mask is not None:
                x = x * eeg_mask
        else:
            x = fnirs
            if fnirs_mask is not None:
                x = x * fnirs_mask
        return self.model(x)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Preprocessed .npz directory")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments") / "loso_results")
    parser.add_argument("--model", type=str, default="robust_fusion",
                        choices=["eeg", "fnirs", "early_fusion", "robust_fusion",
                                 "robust_fusion_concat", "two_tower", "two_tower_gating",
                                 "masked_early_fusion", "late_fusion", "transformer_fusion"])
    parser.add_argument("--task", type=str, default="classification",
                        choices=["classification", "regression"])
    parser.add_argument("--modality-dropout", type=float, default=0.2,
                        help="Training-time modality dropout (for robust_fusion only)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-missing-rates", type=float, nargs="+",
                        default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Skip folds whose checkpoints and per-fold results already exist")
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["cpu", "cuda", "mps"],
                        help="Device to use for training/evaluation")
    return parser.parse_args()


def load_subject(data_dir: Path, subject: int) -> dict[str, np.ndarray]:
    path = data_dir / f"subject_{subject:02d}.npz"
    data = np.load(path)
    return {
        "eeg": data["eeg"],
        "fnirs": data["fnirs"],
        "valence": data["valence"],
        "arousal": data["arousal"],
        "valence_bin": data["valence_bin"],
        "arousal_bin": data["arousal_bin"],
    }


def build_model(model_name: str, eeg_dim: int, fnirs_dim: int, task: str, modality_dropout: float = 0.0) -> nn.Module:
    out_dim = 2  # valence + arousal
    if model_name == "eeg":
        return UnimodalWrapper(UnimodalMLP(eeg_dim, output_dim=out_dim), modality="eeg")
    if model_name == "fnirs":
        return UnimodalWrapper(UnimodalMLP(fnirs_dim, output_dim=out_dim), modality="fnirs")
    if model_name == "early_fusion":
        return EarlyFusionMLP(eeg_dim, fnirs_dim, output_dim=out_dim)
    if model_name == "robust_fusion":
        return MultimodalFusionModel(eeg_dim, fnirs_dim, output_dim=out_dim,
                                     modality_dropout=modality_dropout, use_gating=True)
    if model_name == "robust_fusion_concat":
        return MultimodalFusionModel(eeg_dim, fnirs_dim, output_dim=out_dim,
                                     modality_dropout=modality_dropout, use_gating=False)
    if model_name == "two_tower":
        return MultimodalFusionModel(eeg_dim, fnirs_dim, output_dim=out_dim,
                                     modality_dropout=0.0, use_gating=False)
    if model_name == "two_tower_gating":
        return MultimodalFusionModel(eeg_dim, fnirs_dim, output_dim=out_dim,
                                     modality_dropout=0.0, use_gating=True)
    if model_name == "masked_early_fusion":
        return MaskedEarlyFusionMLP(eeg_dim, fnirs_dim, output_dim=out_dim, mask_prob=modality_dropout)
    if model_name == "late_fusion":
        return LateFusionMLP(eeg_dim, fnirs_dim, output_dim=out_dim)
    if model_name == "transformer_fusion":
        # Parameter-matched attention baseline (~75k params vs 142k reference):
        # d_model=64, 2 layers, ff=128 keeps capacity comparable to the MLPs
        # while retaining channel-token self-attention.
        return CrossModalTransformerFusion(eeg_dim, fnirs_dim, output_dim=out_dim,
                                           d_model=64, nhead=4, num_layers=2,
                                           dim_ff=128, modality_dropout=modality_dropout)
    raise ValueError(f"Unknown model {model_name}")


def get_targets(data: dict, task: str) -> np.ndarray:
    if task == "classification":
        return np.stack([data["valence_bin"], data["arousal_bin"]], axis=1).astype(np.float32)
    # regression: normalize 0-255 -> 0-1
    return np.stack([data["valence"], data["arousal"]], axis=1).astype(np.float32) / 255.0


def create_missing_masks(n: int, p_eeg: float, p_fnirs: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    eeg_mask = (rng.random(n) >= p_eeg).astype(np.float32)
    fnirs_mask = (rng.random(n) >= p_fnirs).astype(np.float32)
    return eeg_mask[:, None], fnirs_mask[:, None]


def evaluate_on_test(
    model: nn.Module,
    x_eeg: np.ndarray,
    x_fnirs: np.ndarray,
    y_true: np.ndarray,
    y_true_raw: dict[str, np.ndarray],
    p_eeg: float,
    p_fnirs: float,
    task: str,
    device: torch.device,
    seed: int,
) -> dict:
    model.eval()
    eeg_mask, fnirs_mask = create_missing_masks(len(x_eeg), p_eeg, p_fnirs, seed=seed)

    ds = TensorDataset(
        torch.from_numpy(x_eeg).float(),
        torch.from_numpy(x_fnirs).float(),
        torch.from_numpy(eeg_mask).float(),
        torch.from_numpy(fnirs_mask).float(),
        torch.from_numpy(y_true).float(),
    )
    loader = DataLoader(ds, batch_size=512, shuffle=False)

    all_pred = []
    with torch.no_grad():
        for eeg, fnirs, em, fm, _ in loader:
            eeg, fnirs, em, fm = eeg.to(device), fnirs.to(device), em.to(device), fm.to(device)
            out = model(eeg, fnirs, eeg_mask=em, fnirs_mask=fm)
            all_pred.append(out.cpu().numpy())
    y_pred = np.concatenate(all_pred, axis=0)

    if task == "classification":
        dims = ["valence", "arousal"]
        results = {}
        for i, dim in enumerate(dims):
            results[dim] = classification_metrics(y_true_raw[dim], y_pred[:, i])
        results["mean_f1"] = float(np.mean([results[d]["f1"] for d in dims]))
        results["mean_auc"] = float(np.mean([results[d]["auc"] for d in dims if not np.isnan(results[d]["auc"])]))
    else:
        y_pred_raw = y_pred * 255.0
        dims = ["valence", "arousal"]
        results = {}
        for i, dim in enumerate(dims):
            results[dim] = regression_metrics(y_true_raw[dim], y_pred_raw[:, i])
        results["mean_ccc"] = float(np.mean([results[d]["ccc"] for d in dims]))
        results["mean_mae"] = float(np.mean([results[d]["mae"] for d in dims]))
    return results


def run_loso(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subjects = args.subjects or list(range(1, 33))

    # Load first subject to infer dimensions
    first = load_subject(args.data_dir, subjects[0])
    eeg_dim = first["eeg"].shape[1]
    fnirs_dim = first["fnirs"].shape[1]
    device = torch.device(args.device)
    print(f"Device: {device}, EEG dim: {eeg_dim}, fNIRS dim: {fnirs_dim}")

    fold_results = []
    for test_subject in subjects:
        print(f"\n=== LOSO fold: test subject {test_subject:02d} ===")
        fold_dir = args.output_dir / f"fold_{test_subject:02d}"
        fold_result_path = fold_dir / "fold_results.json"

        # Resume from fully saved per-fold results if available
        if args.resume and fold_result_path.exists():
            print(f"  Resuming from {fold_result_path}")
            with open(fold_result_path, "r", encoding="utf-8") as f:
                fold_data = json.load(f)
            fold_results.append(fold_data)
            continue

        train_subjects = [s for s in subjects if s != test_subject]
        x_eeg_train = np.concatenate([load_subject(args.data_dir, s)["eeg"] for s in train_subjects], axis=0)
        x_fnirs_train = np.concatenate([load_subject(args.data_dir, s)["fnirs"] for s in train_subjects], axis=0)
        y_train_raw_list = [load_subject(args.data_dir, s) for s in train_subjects]

        y_train = np.concatenate([get_targets(d, args.task) for d in y_train_raw_list], axis=0)

        # Resume from saved model/standardizers if training was already done
        resume_eval = (
            args.resume
            and (fold_dir / "model.pt").exists()
            and (fold_dir / "eeg_std.npz").exists()
            and (fold_dir / "fnirs_std.npz").exists()
        )

        if resume_eval:
            print("  Found existing checkpoint; skipping training.")
            x_eeg_std = Standardizer.load(fold_dir / "eeg_std.npz")
            x_fnirs_std = Standardizer.load(fold_dir / "fnirs_std.npz")
            model = build_model(args.model, eeg_dim, fnirs_dim, args.task, modality_dropout=args.modality_dropout)
            model.load_state_dict(torch.load(fold_dir / "model.pt", map_location=device))
            model = model.to(device)
            history = {}
        else:
            x_eeg_std = Standardizer.fit(x_eeg_train)
            x_fnirs_std = Standardizer.fit(x_fnirs_train)
            x_eeg_train_t = x_eeg_std.transform(x_eeg_train)
            x_fnirs_train_t = x_fnirs_std.transform(x_fnirs_train)

            train_loader, val_loader = make_loaders(x_eeg_train_t, x_fnirs_train_t, y_train, batch_size=args.batch_size)

            model = build_model(args.model, eeg_dim, fnirs_dim, args.task, modality_dropout=args.modality_dropout)
            if args.task == "classification":
                criterion = nn.BCEWithLogitsLoss()
            else:
                criterion = nn.MSELoss()

            model, history = train_model(
                model, train_loader, val_loader, criterion,
                task=args.task, epochs=args.epochs, lr=args.lr, patience=args.patience,
                device=device, verbose=True,
            )

            # Save model + standardizers for this fold
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), fold_dir / "model.pt")
            x_eeg_std.save(fold_dir / "eeg_std.npz")
            x_fnirs_std.save(fold_dir / "fnirs_std.npz")

        # Test subject data
        test_data = load_subject(args.data_dir, test_subject)
        x_eeg_test_t = x_eeg_std.transform(test_data["eeg"])
        x_fnirs_test_t = x_fnirs_std.transform(test_data["fnirs"])
        y_test_raw = {
            "valence": test_data["valence"],
            "arousal": test_data["arousal"],
            "valence_bin": test_data["valence_bin"],
            "arousal_bin": test_data["arousal_bin"],
        }
        if args.task == "classification":
            y_test_metric_raw = {"valence": test_data["valence_bin"], "arousal": test_data["arousal_bin"]}
        else:
            y_test_metric_raw = {"valence": test_data["valence"], "arousal": test_data["arousal"]}

        # Missing-modality scenarios
        scenarios = {
            "both_available": (0.0, 0.0),
            "eeg_missing": (1.0, 0.0),
            "fnirs_missing": (0.0, 1.0),
        }
        for p in args.test_missing_rates:
            scenarios[f"random_p{int(p * 100):03d}"] = (p, p)

        fold_scenario_results = {}
        for scenario, (p_eeg, p_fnirs) in scenarios.items():
            res = evaluate_on_test(
                model, x_eeg_test_t, x_fnirs_test_t,
                get_targets(test_data, args.task),
                y_test_metric_raw,
                p_eeg, p_fnirs, args.task, device, seed=args.seed + test_subject,
            )
            fold_scenario_results[scenario] = res
            metric_key = "mean_f1" if args.task == "classification" else "mean_ccc"
            print(f"  {scenario}: {res[metric_key]:.3f}")

        fold_data = {
            "test_subject": test_subject,
            "scenarios": fold_scenario_results,
            "history": history,
        }
        fold_dir.mkdir(parents=True, exist_ok=True)
        with open(fold_result_path, "w", encoding="utf-8") as f:
            json.dump(fold_data, f, indent=2)
        fold_results.append(fold_data)

    # Aggregate across folds
    aggregated = {}
    scenario_names = fold_results[0]["scenarios"].keys()
    for scenario in scenario_names:
        aggregated[scenario] = {}
        metrics = fold_results[0]["scenarios"][scenario].keys()
        for metric in metrics:
            if isinstance(fold_results[0]["scenarios"][scenario][metric], dict):
                # per-dimension metrics
                aggregated[scenario][metric] = {}
                for sub_metric in fold_results[0]["scenarios"][scenario][metric].keys():
                    vals = [fr["scenarios"][scenario][metric][sub_metric] for fr in fold_results]
                    aggregated[scenario][metric][sub_metric] = float(np.nanmean(vals))
            else:
                vals = [fr["scenarios"][scenario][metric] for fr in fold_results]
                aggregated[scenario][metric] = float(np.nanmean(vals))

    def _jsonify(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: _jsonify(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_jsonify(v) for v in value]
        return value

    summary = {
        "args": _jsonify(vars(args)),
        "fold_results": fold_results,
        "aggregated": aggregated,
    }
    summary_path = args.output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {summary_path}")
    return summary


def main() -> int:
    args = get_args()
    run_loso(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
