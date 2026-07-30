#!/usr/bin/env python3
"""Training utilities and metrics for REFED emotion recognition models."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class Standardizer:
    """Per-feature standardization computed on training data."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1e-8) -> "Standardizer":
        mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        std[std < eps] = 1.0
        return cls(mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> "Standardizer":
        data = np.load(path)
        return cls(data["mean"], data["std"])


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    """Concordance correlation coefficient."""
    x = np.asarray(x).flatten()
    y = np.asarray(y).flatten()
    if len(x) == 0:
        return 0.0
    mean_x, mean_y = np.mean(x), np.mean(y)
    var_x, var_y = np.var(x), np.var(y)
    cov = np.mean((x - mean_x) * (y - mean_y))
    denom = var_x + var_y + (mean_x - mean_y) ** 2
    if denom == 0:
        return 0.0
    return float(2 * cov / denom)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return accuracy, macro-F1 and ROC-AUC for binary labels."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    # y_pred is logit or probability; use 0.5 threshold for hard metrics
    hard = (y_pred >= 0.5).astype(int)
    acc = accuracy_score(y_true, hard)
    f1 = f1_score(y_true, hard, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_pred)
    except ValueError:
        auc = float("nan")
    return {"accuracy": acc, "f1": f1, "auc": auc}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = float(1 - np.sum((y_true - y_pred) ** 2) / (np.sum((y_true - np.mean(y_true)) ** 2) + 1e-8))
    return {"mae": mae, "rmse": rmse, "r2": r2, "ccc": ccc(y_true, y_pred)}


def make_loaders(
    x_eeg: np.ndarray,
    x_fnirs: np.ndarray,
    y: np.ndarray,
    batch_size: int = 256,
    val_ratio: float = 0.1,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders from numpy arrays."""
    n = len(y)
    indices = np.random.permutation(n)
    n_val = max(1, int(n * val_ratio))
    train_idx, val_idx = indices[n_val:], indices[:n_val]

    train_ds = TensorDataset(
        torch.from_numpy(x_eeg[train_idx]).float(),
        torch.from_numpy(x_fnirs[train_idx]).float(),
        torch.from_numpy(y[train_idx]).float(),
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_eeg[val_idx]).float(),
        torch.from_numpy(x_fnirs[val_idx]).float(),
        torch.from_numpy(y[val_idx]).float(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    task: str = "classification",
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 20,
    device: torch.device | None = None,
    verbose: bool = False,
) -> tuple[nn.Module, dict]:
    """Train a model with early stopping.

    Parameters
    ----------
    task : {'classification', 'regression'}
    """
    if device is None:
        device = torch.device("cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=patience // 2)

    best_state = model.state_dict()
    best_loss = float("inf")
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for eeg, fnirs, y in train_loader:
            eeg, fnirs, y = eeg.to(device), fnirs.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(eeg, fnirs)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for eeg, fnirs, y in val_loader:
                eeg, fnirs, y = eeg.to(device), fnirs.to(device), y.to(device)
                out = model(eeg, fnirs)
                loss = criterion(out, y)
                val_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        if epochs_no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    return model, history


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
