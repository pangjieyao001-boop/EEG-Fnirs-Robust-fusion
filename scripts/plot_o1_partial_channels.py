#!/usr/bin/env python3
"""Plot O1 partial channel-missingness curves (figure10_partial_channels.pdf)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "experiments" / "partial_channel_sensitivity.json").read_text())

MODELS = [
    ("early_fusion", "Early fusion", "#56B4E9", "o", "-"),
    ("masked_early_fusion", "Masked early fusion", "#F0E442", "s", "--"),
    ("late_fusion", "Late fusion", "#0072B2", "D", "-."),
    ("robust_fusion", "Robust fusion (gated)", "#CC79A7", "^", "-"),
]
RATES = [0.0, 0.25, 0.5, 0.75]
PANELS = [("eeg_ch_drop", "(a) EEG channels dropped"), ("fnirs_ch_drop", "(b) fNIRS channels dropped")]

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
})

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
for ax, (key, title) in zip(axes, PANELS):
    for mkey, label, color, marker, ls in MODELS:
        means = [DATA[mkey][key][str(r)]["mean"] for r in RATES]
        stds = [DATA[mkey][key][str(r)]["std"] for r in RATES]
        ax.errorbar(RATES, means, yerr=stds, label=label, color=color,
                    marker=marker, linestyle=ls, linewidth=1.4, markersize=4,
                    capsize=2.5, elinewidth=0.9)
    ax.set_title(title)
    ax.set_xlabel("Channel dropout rate")
    ax.set_xticks(RATES)
    ax.set_ylim(0.30, 0.52)
    ax.grid(alpha=0.25, linewidth=0.5)
axes[0].set_ylabel("Macro F1")
axes[1].legend(loc="lower left", frameon=False)
fig.tight_layout()
out = ROOT / "figures" / "figure10_partial_channels.pdf"
fig.savefig(out)
print(f"saved -> {out}")
