#!/usr/bin/env python3
"""Lightweight PyTorch networks for EEG-fNIRS multimodal emotion recognition."""
from __future__ import annotations

import torch
import torch.nn as nn


class ModalityEncoder(nn.Module):
    """Small MLP encoder for one modality."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, latent_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalGatingFusion(nn.Module):
    """Lightweight channel-wise cross-modal gating.

    Each modality's latent representation is re-weighted by a gate derived
    from the other modality.  When one modality is missing, its influence on
    the gate is suppressed by the availability mask, so the surviving modality
    is fused without distortion.

    Parameters
    ----------
    latent_dim : int
        Dimensionality of each modality-specific latent vector.
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        self.gate_e_from_f = nn.Linear(latent_dim, latent_dim)
        self.gate_f_from_e = nn.Linear(latent_dim, latent_dim)
        # Initialise biases to a small positive value so gates start near one
        # (i.e. no modulation) and the model learns to down-weight only
        # task-irrelevant dimensions.
        nn.init.constant_(self.gate_e_from_f.bias, 1.0)
        nn.init.constant_(self.gate_f_from_e.bias, 1.0)

    def forward(
        self,
        z_e: torch.Tensor,
        z_f: torch.Tensor,
        eeg_mask: torch.Tensor | None = None,
        fnirs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        alpha_e = torch.sigmoid(self.gate_e_from_f(z_f))  # gate for EEG based on fNIRS
        alpha_f = torch.sigmoid(self.gate_f_from_e(z_e))  # gate for fNIRS based on EEG

        # If a modality is missing, do not let it modulate the other modality.
        # When available, the learned gate modulates; when missing, the factor
        # is 1.0 so the surviving latent vector passes through unchanged.
        if fnirs_mask is not None:
            avail_f = fnirs_mask.mean(dim=1, keepdim=True)
            alpha_e = 1.0 - avail_f + alpha_e * avail_f
        if eeg_mask is not None:
            avail_e = eeg_mask.mean(dim=1, keepdim=True)
            alpha_f = 1.0 - avail_e + alpha_f * avail_e

        z_e_mod = alpha_e * z_e
        z_f_mod = alpha_f * z_f
        return torch.cat([z_e_mod, z_f_mod], dim=1)


class MultimodalFusionModel(nn.Module):
    """Two-tower model with cross-modal gating and optional training-time modality dropout.

    Parameters
    ----------
    eeg_dim : int
    fnirs_dim : int
    hidden_dim : int
    latent_dim : int
    output_dim : int
        2 for joint valence/arousal prediction.
    modality_dropout : float
        Probability of zeroing out each modality during training (independent).
    use_gating : bool
        If True, use CrossModalGatingFusion; otherwise use simple concatenation.
    """

    def __init__(
        self,
        eeg_dim: int,
        fnirs_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        output_dim: int = 2,
        modality_dropout: float = 0.0,
        dropout: float = 0.3,
        use_gating: bool = True,
    ):
        super().__init__()
        self.eeg_encoder = ModalityEncoder(eeg_dim, hidden_dim, latent_dim, dropout)
        self.fnirs_encoder = ModalityEncoder(fnirs_dim, hidden_dim, latent_dim, dropout)
        self.modality_dropout = modality_dropout
        self.use_gating = use_gating
        self.fusion = CrossModalGatingFusion(latent_dim) if use_gating else None
        self.classifier = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        eeg_mask: torch.Tensor | None = None,
        fnirs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training and self.modality_dropout > 0:
            # Independent training-time modality dropout
            eeg_mask = (torch.rand(eeg.size(0), 1, device=eeg.device) >= self.modality_dropout).float()
            fnirs_mask = (torch.rand(fnirs.size(0), 1, device=fnirs.device) >= self.modality_dropout).float()
            eeg = eeg * eeg_mask
            fnirs = fnirs * fnirs_mask
        else:
            if eeg_mask is not None:
                eeg = eeg * eeg_mask
            if fnirs_mask is not None:
                fnirs = fnirs * fnirs_mask

        z_eeg = self.eeg_encoder(eeg)
        z_fnirs = self.fnirs_encoder(fnirs)
        if self.use_gating:
            z = self.fusion(z_eeg, z_fnirs, eeg_mask=eeg_mask, fnirs_mask=fnirs_mask)
        else:
            z = torch.cat([z_eeg, z_fnirs], dim=1)
        return self.classifier(z)


class EarlyFusionMLP(nn.Module):
    """Concatenate EEG and fNIRS features and pass through MLP."""

    def __init__(
        self,
        eeg_dim: int,
        fnirs_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        input_dim = eeg_dim + fnirs_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        eeg_mask: torch.Tensor | None = None,
        fnirs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if eeg_mask is not None:
            eeg = eeg * eeg_mask
        if fnirs_mask is not None:
            fnirs = fnirs * fnirs_mask
        x = torch.cat([eeg, fnirs], dim=1)
        return self.net(x)


class MaskedEarlyFusionMLP(nn.Module):
    """Early-fusion MLP trained with random modality masking.

    At training time each modality is zeroed independently with probability
    ``mask_prob``.  At test time the supplied availability masks are applied,
    so the model can operate with missing modalities without retraining.
    """

    def __init__(
        self,
        eeg_dim: int,
        fnirs_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 2,
        mask_prob: float = 0.0,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.mask_prob = mask_prob
        input_dim = eeg_dim + fnirs_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        eeg_mask: torch.Tensor | None = None,
        fnirs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training and self.mask_prob > 0:
            eeg_mask_train = (torch.rand(eeg.size(0), 1, device=eeg.device) >= self.mask_prob).float()
            fnirs_mask_train = (torch.rand(fnirs.size(0), 1, device=fnirs.device) >= self.mask_prob).float()
            eeg = eeg * eeg_mask_train
            fnirs = fnirs * fnirs_mask_train
        else:
            if eeg_mask is not None:
                eeg = eeg * eeg_mask
            if fnirs_mask is not None:
                fnirs = fnirs * fnirs_mask
        x = torch.cat([eeg, fnirs], dim=1)
        return self.net(x)


class LateFusionMLP(nn.Module):
    """Train separate EEG and fNIRS MLPs and average their predictions.

    The two branch outputs are weighted by the supplied availability masks,
    so missing modalities contribute zero mass at test time.
    """

    def __init__(
        self,
        eeg_dim: int,
        fnirs_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.eeg_branch = UnimodalMLP(eeg_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout)
        self.fnirs_branch = UnimodalMLP(fnirs_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout)

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        eeg_mask: torch.Tensor | None = None,
        fnirs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_eeg = self.eeg_branch(eeg)
        out_fnirs = self.fnirs_branch(fnirs)

        # Availability weights: (B, 1)
        if eeg_mask is not None:
            w_eeg = eeg_mask.mean(dim=1, keepdim=True)
        else:
            w_eeg = torch.ones((eeg.size(0), 1), device=eeg.device)
        if fnirs_mask is not None:
            w_fnirs = fnirs_mask.mean(dim=1, keepdim=True)
        else:
            w_fnirs = torch.ones((fnirs.size(0), 1), device=fnirs.device)

        denom = w_eeg + w_fnirs + 1e-8
        return (w_eeg * out_eeg + w_fnirs * out_fnirs) / denom


class UnimodalMLP(nn.Module):
    """MLP operating on a single modality."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalTransformerFusion(nn.Module):
    """Cross-modal transformer over per-channel tokens.

    EEG features (n_eeg_ch x 5 band powers) and fNIRS features
    (n_fnirs_ch x 9 HbO/HbR/HbT statistics) are reshaped into per-channel
    tokens, projected to ``d_model``, prefixed with a [CLS] token, and
    encoded by a standard transformer encoder.  The [CLS] representation
    feeds the output head.  This is a stronger, attention-based fusion
    baseline used to test whether missing-modality collapse also affects
    deep architectures, and whether train-time modality dropout rescues
    them (backbone-agnostic robustness).

    Supports the same modality-dropout / zero-mask interface as
    :class:`MultimodalFusionModel`.
    """

    def __init__(
        self,
        eeg_dim: int,
        fnirs_dim: int,
        n_eeg_bands: int = 5,
        n_fnirs_stats: int = 9,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_ff: int = 192,
        output_dim: int = 2,
        modality_dropout: float = 0.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        if eeg_dim % n_eeg_bands != 0:
            raise ValueError(f"eeg_dim {eeg_dim} not divisible by {n_eeg_bands} bands")
        if fnirs_dim % n_fnirs_stats != 0:
            raise ValueError(f"fnirs_dim {fnirs_dim} not divisible by {n_fnirs_stats} stats")
        self.n_eeg_ch = eeg_dim // n_eeg_bands
        self.n_fnirs_ch = fnirs_dim // n_fnirs_stats
        self.n_eeg_bands = n_eeg_bands
        self.n_fnirs_stats = n_fnirs_stats
        self.modality_dropout = modality_dropout

        self.eeg_proj = nn.Linear(n_eeg_bands, d_model)
        self.fnirs_proj = nn.Linear(n_fnirs_stats, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.eeg_mod_embed = nn.Parameter(torch.zeros(1, 1, d_model))
        self.fnirs_mod_embed = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.eeg_mod_embed, std=0.02)
        nn.init.trunc_normal_(self.fnirs_mod_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, output_dim))

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        eeg_mask: torch.Tensor | None = None,
        fnirs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training and self.modality_dropout > 0:
            eeg_mask = (torch.rand(eeg.size(0), 1, device=eeg.device) >= self.modality_dropout).float()
            fnirs_mask = (torch.rand(fnirs.size(0), 1, device=fnirs.device) >= self.modality_dropout).float()
            eeg = eeg * eeg_mask
            fnirs = fnirs * fnirs_mask
        else:
            if eeg_mask is not None:
                eeg = eeg * eeg_mask
            if fnirs_mask is not None:
                fnirs = fnirs * fnirs_mask

        b = eeg.size(0)
        tok_eeg = self.eeg_proj(eeg.view(b, self.n_eeg_ch, self.n_eeg_bands)) + self.eeg_mod_embed
        tok_fnirs = self.fnirs_proj(fnirs.view(b, self.n_fnirs_ch, self.n_fnirs_stats)) + self.fnirs_mod_embed
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, tok_eeg, tok_fnirs], dim=1)
        encoded = self.encoder(tokens)
        return self.head(encoded[:, 0])
