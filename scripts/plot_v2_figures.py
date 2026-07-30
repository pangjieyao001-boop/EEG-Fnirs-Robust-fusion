#!/usr/bin/env python3
"""Regenerate the 7 paper data figures from v2 experiment results.

Data source: experiments/{cls,reg}_<model>_v2/summary.json
  each summary.json -> {"fold_results": [{"test_subject": int,
                                           "scenarios": {scn: {...}}}]}
  32 folds (LOSO), scenarios: both_available, eeg_missing, fnirs_missing,
  random_p000/p010/p025/p050/p075/p100.

Error bars are the sample standard deviation across the 32 folds
(np.std(..., ddof=1)).

Outputs (PDF, vector) are written to research-project/figures/ and
overwrite the previous v1-based figures of the same name.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
FIG_DIR = ROOT / "figures"

# --------------------------------------------------------------------------
# Model registry: fixed order, display labels and a unified color map.
# Color-blind friendly Okabe-Ito palette; the same model keeps the same
# color in every figure.
# --------------------------------------------------------------------------
MODEL_KEYS = [
    "eeg", "fnirs", "early_fusion", "two_tower", "masked_early_fusion",
    "late_fusion", "robust_fusion_concat", "robust_fusion",
]
MODEL_LABELS = {
    "eeg": "EEG-only",
    "fnirs": "fNIRS-only",
    "early_fusion": "Early fusion",
    "two_tower": "Two-tower (no dropout)",
    "masked_early_fusion": "Masked early fusion",
    "late_fusion": "Late fusion",
    "robust_fusion_concat": "Robust fusion (concat)",
    "robust_fusion": "Robust fusion (gated)",
}
# Okabe-Ito palette (8 distinguishable colors, one per model)
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73",
      "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
MODEL_COLORS = dict(zip(MODEL_KEYS, OI))


def exp_dir_name(prefix: str, key: str) -> str:
    """Experiment directory name for a model key.

    robust_fusion_concat has no _v2 suffix (it is already the v2 config);
    every other model uses the _v2 suffix.
    """
    suffix = "" if key == "robust_fusion_concat" else "_v2"
    return f"{prefix}_{key}{suffix}"


# --------------------------------------------------------------------------
# Data loading helpers
# --------------------------------------------------------------------------
def load_summary(prefix: str, key: str) -> dict:
    path = EXP_DIR / exp_dir_name(prefix, key) / "summary.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fold_values(summary: dict, scenario: str, *metric_path: str) -> np.ndarray:
    """Per-fold metric values, e.g. fold_values(s, 'both_available', 'mean_f1')
    or fold_values(s, 'both_available', 'valence', 'f1')."""
    vals = []
    for fold in summary["fold_results"]:
        m = fold["scenarios"][scenario]
        for k in metric_path:
            m = m[k]
        vals.append(float(m))
    return np.asarray(vals)


def mean_std(values: np.ndarray) -> tuple[float, float]:
    """Mean and sample std (ddof=1) across folds."""
    return float(np.mean(values)), float(np.std(values, ddof=1))


RANDOM_PS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
RANDOM_SCNS = [f"random_p{int(round(p * 100)):03d}" for p in RANDOM_PS]
STRUCT_SCNS = ["both_available", "eeg_missing", "fnirs_missing"]
STRUCT_LABELS = ["Both", "EEG missing", "fNIRS missing"]
ROBUST_KEYS = ["early_fusion", "robust_fusion_concat", "robust_fusion"]

# --------------------------------------------------------------------------
# Global style
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "errorbar.capsize": 2.5,
    "figure.dpi": 110,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

ERR_KW = dict(ecolor="0.25", elinewidth=0.8, capthick=0.8)


def set_model_xticks(ax, x) -> None:
    """Rotated single-line model-name tick labels (two-line variants overlap
    at this panel width, so rotation is used instead)."""
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[k] for k in MODEL_KEYS],
                       rotation=28, ha="right", fontsize=7.5)


def save(fig: plt.Figure, name: str) -> None:
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# --------------------------------------------------------------------------
# Figure 2: classification model comparison
# --------------------------------------------------------------------------
def figure2(cls: dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.6))

    # (a) Macro F1, both_available
    means, stds = [], []
    for k in MODEL_KEYS:
        m, s = mean_std(fold_values(cls[k], "both_available", "mean_f1"))
        means.append(m)
        stds.append(s)
    x = np.arange(len(MODEL_KEYS))
    bars = ax1.bar(x, means, yerr=stds, color=[MODEL_COLORS[k] for k in MODEL_KEYS],
                   edgecolor="black", linewidth=0.4, error_kw=ERR_KW)
    for xi, m in zip(x, means):
        ax1.text(xi, m + 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax1.set_ylim(0, max(np.array(means) + np.array(stds)) * 1.22)
    set_model_xticks(ax1, x)
    ax1.set_ylabel("Macro F1")
    ax1.set_title("(a) Both modalities available", fontsize=9)

    # (b) valence vs arousal F1, grouped bars
    width = 0.38
    top = 0.0
    for j, dim in enumerate(["valence", "arousal"]):
        ms, ss = [], []
        for k in MODEL_KEYS:
            m, s = mean_std(fold_values(cls[k], "both_available", dim, "f1"))
            ms.append(m)
            ss.append(s)
        top = max(top, max(np.array(ms) + np.array(ss)))
        ax2.bar(x + (j - 0.5) * width, ms, width, yerr=ss,
                color=[MODEL_COLORS[k] for k in MODEL_KEYS],
                edgecolor="black", linewidth=0.4, error_kw=ERR_KW,
                alpha=1.0 if j == 0 else 0.5,
                label=dim.capitalize())
    ax2.set_ylim(0, top * 1.35)  # headroom so the legend clears the bars
    set_model_xticks(ax2, x)
    ax2.set_ylabel("F1")
    ax2.set_title("(b) Valence vs. arousal F1", fontsize=9)
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=7,
               handlelength=1.2, columnspacing=0.8)

    fig.tight_layout(w_pad=2.0)
    save(fig, "figure2_cls_model_comparison.pdf")

    print("  fig2a both_available Macro F1 (mean±std):")
    for k, m, s in zip(MODEL_KEYS, means, stds):
        print(f"    {MODEL_LABELS[k]:26s} {m:.4f} ± {s:.4f}")


# --------------------------------------------------------------------------
# Figure 4: regression model comparison
# --------------------------------------------------------------------------
def figure4(reg: dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.6))
    x = np.arange(len(MODEL_KEYS))
    colors = [MODEL_COLORS[k] for k in MODEL_KEYS]

    # (a) mean CCC
    means, stds = [], []
    for k in MODEL_KEYS:
        m, s = mean_std(fold_values(reg[k], "both_available", "mean_ccc"))
        means.append(m)
        stds.append(s)
    ax1.bar(x, means, yerr=stds, color=colors, edgecolor="black",
            linewidth=0.4, error_kw=ERR_KW)
    for xi, m in zip(x, means):
        ax1.text(xi, m + 0.004, f"{m:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax1.set_ylim(0, max(np.array(means) + np.array(stds)) * 1.25)
    set_model_xticks(ax1, x)
    ax1.set_ylabel("Mean CCC")
    ax1.set_title("(a) Concordance correlation", fontsize=9)

    # (b) mean MAE (SAM units 0-255)
    mae_means, mae_stds = [], []
    for k in MODEL_KEYS:
        m, s = mean_std(fold_values(reg[k], "both_available", "mean_mae"))
        mae_means.append(m)
        mae_stds.append(s)
    ax2.bar(x, mae_means, yerr=mae_stds, color=colors, edgecolor="black",
            linewidth=0.4, error_kw=ERR_KW)
    for xi, m in zip(x, mae_means):
        ax2.text(xi, m + 1.0, f"{m:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_ylim(0, max(np.array(mae_means) + np.array(mae_stds)) * 1.25)
    set_model_xticks(ax2, x)
    ax2.set_ylabel("Mean MAE (SAM 0–255)")
    ax2.set_title("(b) Mean absolute error", fontsize=9)

    fig.tight_layout(w_pad=2.0)
    save(fig, "figure4_reg_model_comparison.pdf")

    print("  fig4 both_available mean CCC / MAE (mean±std):")
    for i, k in enumerate(MODEL_KEYS):
        print(f"    {MODEL_LABELS[k]:26s} CCC {means[i]:.4f} ± {stds[i]:.4f}   "
              f"MAE {mae_means[i]:.2f} ± {mae_stds[i]:.2f}")


# --------------------------------------------------------------------------
# Figures 3 & 5: robustness (shared helpers)
# --------------------------------------------------------------------------
def plot_robustness_panel(ax, data: dict[str, dict], metric_path: tuple[str, ...],
                          ylabel: str, title: str, legend: bool = False) -> None:
    markers = {"early_fusion": "o", "robust_fusion_concat": "s", "robust_fusion": "^"}
    for k in ROBUST_KEYS:
        means, stds = [], []
        for scn in RANDOM_SCNS:
            m, s = mean_std(fold_values(data[k], scn, *metric_path))
            means.append(m)
            stds.append(s)
        ax.errorbar(RANDOM_PS, means, yerr=stds, marker=markers[k],
                    color=MODEL_COLORS[k], label=MODEL_LABELS[k],
                    elinewidth=0.8, capthick=0.8, **{})
    ax.set_xlabel("Random modality missing rate $p$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.set_xticks(RANDOM_PS)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    if legend:
        ax.legend(frameon=False, loc="lower left")


def plot_structured_panel(ax, data: dict[str, dict], metric_path: tuple[str, ...],
                          ylabel: str, title: str, legend: bool = False) -> None:
    x = np.arange(len(STRUCT_SCNS))
    width = 0.26
    for j, k in enumerate(ROBUST_KEYS):
        means, stds = [], []
        for scn in STRUCT_SCNS:
            m, s = mean_std(fold_values(data[k], scn, *metric_path))
            means.append(m)
            stds.append(s)
        ax.bar(x + (j - 1) * width, means, width, yerr=stds,
               color=MODEL_COLORS[k], edgecolor="black", linewidth=0.4,
               error_kw=ERR_KW, label=MODEL_LABELS[k])
    ax.set_xticks(x)
    ax.set_xticklabels(STRUCT_LABELS)
    ax.set_xlabel("Available modality")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=9)
    if legend:
        ax.legend(frameon=False, loc="upper right")


def figure3(cls: dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.7))
    plot_robustness_panel(ax1, cls, ("mean_f1",), "Macro F1",
                          "(a) Random missing-rate degradation", legend=True)
    ax1.set_ylim(bottom=0)
    plot_structured_panel(ax2, cls, ("mean_f1",), "Macro F1",
                          "(b) Structured missing-modality ablation")
    fig.tight_layout(w_pad=2.0)
    save(fig, "figure3_cls_robustness.pdf")

    print("  fig3a Macro F1 vs p (mean±std):")
    for k in ROBUST_KEYS:
        row = []
        for scn in RANDOM_SCNS:
            m, s = mean_std(fold_values(cls[k], scn, "mean_f1"))
            row.append(f"{m:.3f}±{s:.3f}")
        print(f"    {MODEL_LABELS[k]:26s} " + "  ".join(row))
    print("  fig3b structured Macro F1 (mean±std):")
    for k in ROBUST_KEYS:
        row = []
        for scn in STRUCT_SCNS:
            m, s = mean_std(fold_values(cls[k], scn, "mean_f1"))
            row.append(f"{m:.3f}±{s:.3f}")
        print(f"    {MODEL_LABELS[k]:26s} " + "  ".join(row))


def figure5(reg: dict[str, dict]) -> None:
    # Left column: (a) CCC curve (top) and MAE curve (bottom), sharing the
    # panel label (a); right column spanning both rows: (b) structured CCC bars.
    fig = plt.figure(figsize=(7.1, 3.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.65, wspace=0.45)
    ax_ccc = fig.add_subplot(gs[0, 0])
    ax_mae = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[:, 1])

    plot_robustness_panel(ax_ccc, reg, ("mean_ccc",), "Mean CCC",
                          "(a) Random missing-rate degradation", legend=True)
    ax_ccc.legend_.set_loc("upper right")  # curves decay to 0 at high p
    plot_robustness_panel(ax_mae, reg, ("mean_mae",), "Mean MAE (SAM 0–255)", "")
    ax_mae.set_ylim(bottom=0)
    plot_structured_panel(ax_bar, reg, ("mean_ccc",), "Mean CCC",
                          "(b) Structured missing-modality ablation")
    ax_bar.tick_params(axis="x", labelrotation=18)
    for lab in ax_bar.get_xticklabels():
        lab.set_ha("right")

    save(fig, "figure5_reg_robustness.pdf")

    print("  fig5a mean CCC vs p (mean±std):")
    for k in ROBUST_KEYS:
        row = []
        for scn in RANDOM_SCNS:
            m, s = mean_std(fold_values(reg[k], scn, "mean_ccc"))
            row.append(f"{m:.3f}±{s:.3f}")
        print(f"    {MODEL_LABELS[k]:26s} " + "  ".join(row))
    print("  fig5a mean MAE vs p (mean±std):")
    for k in ROBUST_KEYS:
        row = []
        for scn in RANDOM_SCNS:
            m, s = mean_std(fold_values(reg[k], scn, "mean_mae"))
            row.append(f"{m:.1f}±{s:.1f}")
        print(f"    {MODEL_LABELS[k]:26s} " + "  ".join(row))
    print("  fig5b structured mean CCC (mean±std):")
    for k in ROBUST_KEYS:
        row = []
        for scn in STRUCT_SCNS:
            m, s = mean_std(fold_values(reg[k], scn, "mean_ccc"))
            row.append(f"{m:.3f}±{s:.3f}")
        print(f"    {MODEL_LABELS[k]:26s} " + "  ".join(row))


# --------------------------------------------------------------------------
# Dropout ablation (classification only)
# --------------------------------------------------------------------------
def dropout_ablation() -> None:
    ps = [0.0, 0.1, 0.2, 0.3, 0.5]
    tags = [f"p{int(p * 100):02d}" for p in ps]
    scen_styles = [  # (scenario, label, color, marker)
        ("both_available", "Both available", "#0072B2", "o"),
        ("eeg_missing", "EEG missing", "#D55E00", "s"),
        ("fnirs_missing", "fNIRS missing", "#009E73", "^"),
    ]

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    print("  dropout ablation Macro F1 (mean±std):")
    for scn, label, color, marker in scen_styles:
        means, stds = [], []
        for tag in tags:
            path = EXP_DIR / f"cls_robust_fusion_v2_{tag}" / "summary.json"
            with open(path, "r", encoding="utf-8") as f:
                s = json.load(f)
            m, sd = mean_std(fold_values(s, scn, "mean_f1"))
            means.append(m)
            stds.append(sd)
        ax.errorbar(ps, means, yerr=stds, marker=marker, color=color,
                    label=label, elinewidth=0.8, capthick=0.8)
        print(f"    {label:14s} " +
              "  ".join(f"{m:.3f}±{sd:.3f}" for m, sd in zip(means, stds)))

    ax.set_xlabel("Training modality-dropout probability $p$")
    ax.set_ylabel("Macro F1")
    ax.set_xticks(ps)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    save(fig, "dropout_ablation.pdf")


# --------------------------------------------------------------------------
# Figure 6: per-subject distributions (box + scatter)
# --------------------------------------------------------------------------
def figure6(cls: dict[str, dict], reg: dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.9))
    rng = np.random.default_rng(42)

    def panel(ax, data, metric_path, ylabel, title, ylim0):
        series = [fold_values(data[k], "both_available", *metric_path)
                  for k in MODEL_KEYS]
        bp = ax.boxplot(series, patch_artist=True, widths=0.55,
                        medianprops=dict(color="black", linewidth=1.1),
                        boxprops=dict(linewidth=0.7),
                        whiskerprops=dict(linewidth=0.7),
                        capprops=dict(linewidth=0.7),
                        flierprops=dict(markersize=0))  # scatter shows all points
        for patch, k in zip(bp["boxes"], MODEL_KEYS):
            patch.set_facecolor(MODEL_COLORS[k])
            patch.set_alpha(0.55)
        for i, (vals, k) in enumerate(zip(series, MODEL_KEYS)):
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(np.full(len(vals), i + 1) + jitter, vals, s=6,
                       color=MODEL_COLORS[k], edgecolor="black", linewidth=0.25,
                       alpha=0.85, zorder=3)
        set_model_xticks(ax, np.arange(1, len(MODEL_KEYS) + 1))
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Model")
        ax.set_title(title, fontsize=9)
        if ylim0:
            ax.set_ylim(bottom=0)

    panel(ax1, cls, ("mean_f1",), "Macro F1", "(a) Per-subject Macro F1", True)
    panel(ax2, reg, ("mean_ccc",), "Mean CCC", "(b) Per-subject mean CCC", False)
    ax2.axhline(0, color="0.4", linewidth=0.6, linestyle=":")

    fig.tight_layout(w_pad=2.0)
    save(fig, "figure6_per_subject_distribution.pdf")


# --------------------------------------------------------------------------
# Figure 8: subject x model heatmaps
# --------------------------------------------------------------------------
def figure8(cls: dict[str, dict], reg: dict[str, dict]) -> None:
    def matrix(data, metric_path):
        # rows = models, cols = subjects sorted by subject id
        rows = []
        for k in MODEL_KEYS:
            folds = sorted(data[k]["fold_results"], key=lambda f: f["test_subject"])
            row = []
            for fold in folds:
                m = fold["scenarios"]["both_available"]
                for kk in metric_path:
                    m = m[kk]
                row.append(float(m))
            rows.append(row)
        return np.asarray(rows)

    f1 = matrix(cls, ("mean_f1",))
    ccc = matrix(reg, ("mean_ccc",))
    subjects = [f"S{i + 1:02d}" for i in range(f1.shape[1])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.3))
    for ax, mat, title, cbar_lab in [
        (ax1, f1, "(a) Classification Macro F1 per subject", "Macro F1"),
        (ax2, ccc, "(b) Regression mean CCC per subject", "Mean CCC"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="viridis",
                       vmin=float(mat.min()), vmax=float(mat.max()))
        ax.set_xticks(range(len(subjects)))
        ax.set_xticklabels(subjects, rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(MODEL_KEYS)))
        ax.set_yticklabels([MODEL_LABELS[k] for k in MODEL_KEYS], fontsize=7.5)
        ax.set_xlabel("Test subject")
        ax.set_title(title, fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(cbar_lab, fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        print(f"  fig8 {cbar_lab}: range [{mat.min():.4f}, {mat.max():.4f}]")

    fig.tight_layout(w_pad=1.2)
    save(fig, "figure8_subject_model_heatmap.pdf")


# --------------------------------------------------------------------------
def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cls = {k: load_summary("cls", k) for k in MODEL_KEYS}
    reg = {k: load_summary("reg", k) for k in MODEL_KEYS}

    figure2(cls)
    figure4(reg)
    figure3(cls)
    figure5(reg)
    dropout_ablation()
    figure6(cls, reg)
    figure8(cls, reg)


if __name__ == "__main__":
    main()
