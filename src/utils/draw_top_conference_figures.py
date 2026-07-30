"""
Draw publication-quality framework/architecture figures for the EEG-fNIRS paper.

This script applies the structured-prompt principles from
`paper-framework-figure-studio-pro` (modular blocks, edge labels, source-faithful
arrows, muted palette) but renders them as vector PDF/PNG with matplotlib so the
output is reproducible and journal-ready.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# --- Configuration --------------------------------------------------------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# Muted palette suitable for IEEE/ACM/Nature line-art schematics
COLORS = {
    'eeg': '#4A90A4',       # muted teal
    'fnirs': '#C46B5C',     # soft coral
    'fusion': '#8FA68E',    # sage green
    'output': '#D4A03A',    # warm sand
    'mask': '#7D7D7D',      # gray
    'text': '#222222',
    'arrow': '#555555',
    'bg': '#FFFFFF',
}

# Output directory: project-root/figures/draft
OUT_DIR = Path(__file__).resolve().parents[2] / 'figures' / 'draft'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def stage_box(ax, xy, width, height, title, body_lines, color,
              fontsize_title=9, fontsize_body=8, radius=0.06):
    """Draw a stage box with title and body text, line-art style."""
    x, y = xy
    # Light fill + colored border
    box = FancyBboxPatch(xy, width, height,
                         boxstyle=f"round,pad=0.02,rounding_size={radius}",
                         facecolor=color, edgecolor=color, linewidth=1.2,
                         alpha=0.12, zorder=2)
    ax.add_patch(box)
    # Border again for full opacity edge
    edge = FancyBboxPatch(xy, width, height,
                          boxstyle=f"round,pad=0.02,rounding_size={radius}",
                          facecolor='none', edgecolor=color, linewidth=1.2,
                          zorder=3)
    ax.add_patch(edge)
    # Title
    ax.text(x + width / 2, y + height - 0.18, title,
            ha='center', va='top', fontsize=fontsize_title,
            weight='bold', color=color, zorder=4)
    # Body
    body = '\n'.join(body_lines)
    ax.text(x + width / 2, y + height / 2 - 0.05, body,
            ha='center', va='center', fontsize=fontsize_body,
            color=COLORS['text'], zorder=4)
    return box


def sub_box(ax, xy, width, height, text, color, fontsize=8, bold=False):
    """Small filled sub-box."""
    x, y = xy
    box = FancyBboxPatch(xy, width, height,
                         boxstyle="round,pad=0.02,rounding_size=0.04",
                         facecolor=color, edgecolor='none', alpha=0.85, zorder=3)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x + width / 2, y + height / 2, text,
            ha='center', va='center', fontsize=fontsize,
            color='white', weight=weight, zorder=4)
    return box


def arrow(ax, start, end, color=None, style='->', lw=1.1, mutation=0.10,
          label=None, label_offset=(0, 0.10), label_size=8, ls='-'):
    """Draw an arrow between two points."""
    if color is None:
        color = COLORS['arrow']
    arr = FancyArrowPatch(start, end, arrowstyle=style, color=color,
                          linewidth=lw, mutation_scale=mutation,
                          linestyle=ls, zorder=1)
    ax.add_patch(arr)
    if label:
        mid = ((start[0] + end[0]) / 2 + label_offset[0],
               (start[1] + end[1]) / 2 + label_offset[1])
        ax.text(*mid, label, fontsize=label_size, ha='center', va='bottom',
                color=COLORS['text'], zorder=4)
    return arr


def draw_framework_figure():
    """Figure 1: overall method pipeline."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis('off')

    # Title
    ax.text(5, 4.0, 'Robust EEG-fNIRS Fusion Framework for Emotion Recognition',
            ha='center', va='top', fontsize=15, weight='bold', color=COLORS['text'])

    y_stage = 2.1
    h = 1.25
    w = 1.55
    gap = 0.38

    # A. Input
    x0 = 0.35
    stage_box(ax, (x0, y_stage), w, h, 'A. Input',
              ['EEG (64 ch, 1000 Hz)', 'fNIRS (51 ch, 47.6 Hz)',
               'Video stimulus', 'Joystick labels'],
              COLORS['eeg'])

    # B. Preprocessing
    x1 = x0 + w + gap
    stage_box(ax, (x1, y_stage), w, h, 'B. Preprocessing',
              ['Baseline correction', 'Band-pass / CAR',
               'Welch PSD (EEG)', 'HbO/HbR/HbT stats (fNIRS)'],
              '#6A8EAE')
    arrow(ax, (x0 + w, y_stage + h / 2), (x1, y_stage + h / 2))

    # C. Modality encoders (two sub-boxes inside)
    x2 = x1 + w + gap
    stage_box(ax, (x2 - 0.05, y_stage - 0.05), w + 0.1, h + 0.1,
              'C. Modality encoders', [], COLORS['eeg'])
    we = 0.62
    he = 0.72
    ye = y_stage + 0.22
    sub_box(ax, (x2 + 0.12, ye), we, he, 'EEG\nencoder $g_e$',
            COLORS['eeg'], fontsize=8, bold=True)
    sub_box(ax, (x2 + w - we - 0.12, ye), we, he, 'fNIRS\nencoder $g_f$',
            COLORS['fnirs'], fontsize=8, bold=True)
    arrow(ax, (x1 + w, y_stage + h / 2), (x2 + 0.12 + we / 2, ye + he),
          label=r'$\mathbf{x}_e$', label_offset=(0, 0.08), label_size=8)
    arrow(ax, (x1 + w, y_stage + h / 2), (x2 + w - we / 2 - 0.12, ye + he),
          label=r'$\mathbf{x}_f$', label_offset=(0, 0.08), label_size=8)

    # Train-time modality dropout
    drop_x = x2 + w / 2
    drop_y = y_stage + h + 0.35
    drop_w = 2.0
    drop = FancyBboxPatch((drop_x - drop_w / 2, drop_y), drop_w, 0.42,
                          boxstyle="round,pad=0.02,rounding_size=0.08",
                          facecolor=COLORS['mask'], edgecolor='none', alpha=0.85, zorder=3)
    ax.add_patch(drop)
    ax.text(drop_x, drop_y + 0.21, r'Train-time modality dropout $p=0.2$',
            ha='center', va='center', fontsize=8, color='white', weight='bold')
    arrow(ax, (drop_x - 0.35, drop_y), (x2 + 0.12 + we / 2, ye + he),
          ls='--', lw=1.0, label=r'$m_e$', label_offset=(0.05, 0.06), label_size=8)
    arrow(ax, (drop_x + 0.35, drop_y), (x2 + w - we / 2 - 0.12, ye + he),
          ls='--', lw=1.0, label=r'$m_f$', label_offset=(0.05, 0.06), label_size=8)

    # D. Fusion
    x3 = x2 + w + gap
    stage_box(ax, (x3, y_stage), w, h, 'D. Fusion classifier',
              ['Concatenate', r'$[\mathbf{z}_e; \mathbf{z}_f]$',
               'Classifier $h$', '(2-layer MLP)'],
              COLORS['fusion'])
    arrow(ax, (x2 + 0.12 + we, ye + he / 2), (x3, y_stage + h / 2),
          label=r'$\mathbf{z}_e$', label_offset=(0.02, 0.08), label_size=8)
    arrow(ax, (x2 + w - 0.12, ye + he / 2), (x3, y_stage + h / 2),
          label=r'$\mathbf{z}_f$', label_offset=(-0.02, 0.08), label_size=8)

    # E. Outputs
    x4 = x3 + w + gap
    stage_box(ax, (x4, y_stage), w, h, 'E. Outputs',
              ['Valence / Arousal',
               'Binary classification',
               'Continuous regression'],
              COLORS['output'])
    arrow(ax, (x3 + w, y_stage + h / 2), (x4, y_stage + h / 2))

    # Test-time note
    note_y = 0.78
    ax.text(5, note_y,
            'At test time: zero-mask missing modality, run the same network, no retraining or imputation.',
            ha='center', va='center', fontsize=9, style='italic',
            color=COLORS['text'],
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#F7F7F7',
                      edgecolor='#CCCCCC', linewidth=1.0))

    # Legend
    legend_items = [
        (COLORS['eeg'], 'EEG pathway'),
        (COLORS['fnirs'], 'fNIRS pathway'),
        (COLORS['fusion'], 'Fusion'),
        (COLORS['output'], 'Output'),
    ]
    lx, ly = 6.6, 0.25
    for i, (c, label) in enumerate(legend_items):
        rect = FancyBboxPatch((lx + i * 1.15, ly), 0.18, 0.18,
                              boxstyle="round,pad=0.02,rounding_size=0.03",
                              facecolor=c, edgecolor='none')
        ax.add_patch(rect)
        ax.text(lx + i * 1.15 + 0.25, ly + 0.09, label, fontsize=8, va='center')

    plt.tight_layout()
    out_pdf = OUT_DIR / 'framework_figure_v1.pdf'
    out_png = OUT_DIR / 'framework_figure_v1.png'
    fig.savefig(out_pdf, bbox_inches='tight', facecolor='white', dpi=300)
    fig.savefig(out_png, bbox_inches='tight', facecolor='white', dpi=150)
    print('Saved', out_pdf, out_png)
    plt.close(fig)


def draw_architecture_figure():
    """Figure 2: detailed robust fusion model architecture."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 5.0)
    ax.axis('off')

    ax.text(4.25, 4.75, 'Proposed Robust Fusion Model with Modality Dropout',
            ha='center', va='top', fontsize=14, weight='bold', color=COLORS['text'])

    # Two parallel towers
    x_in = 0.6
    y_e = 3.0
    y_f = 0.85
    w_in = 1.0
    h_in = 0.65

    # Inputs
    sub_box(ax, (x_in, y_e), w_in, h_in, r'Input $\mathbf{x}_e$',
            COLORS['eeg'], fontsize=9)
    sub_box(ax, (x_in, y_f), w_in, h_in, r'Input $\mathbf{x}_f$',
            COLORS['fnirs'], fontsize=9)

    # Masks
    x_m = 2.0
    sub_box(ax, (x_m, y_e + 0.05), 0.75, 0.55, r'Mask $m_e$',
            COLORS['mask'], fontsize=8)
    sub_box(ax, (x_m, y_f + 0.05), 0.75, 0.55, r'Mask $m_f$',
            COLORS['mask'], fontsize=8)
    arrow(ax, (x_in + w_in, y_e + h_in / 2), (x_m, y_e + 0.32))
    arrow(ax, (x_in + w_in, y_f + h_in / 2), (x_m, y_f + 0.32))

    # Encoders
    x_enc = 3.1
    w_enc = 1.0
    h_enc = 1.1
    sub_box(ax, (x_enc, y_e - 0.18), w_enc, h_enc,
            'EEG encoder\n$g_e$\n(2-layer MLP)',
            COLORS['eeg'], fontsize=8, bold=True)
    sub_box(ax, (x_enc, y_f - 0.18), w_enc, h_enc,
            'fNIRS encoder\n$g_f$\n(2-layer MLP)',
            COLORS['fnirs'], fontsize=8, bold=True)
    arrow(ax, (x_m + 0.75, y_e + 0.32), (x_enc, y_e + 0.37),
          label=r'$m_e \odot \mathbf{x}_e$', label_offset=(0.0, 0.08), label_size=7)
    arrow(ax, (x_m + 0.75, y_f + 0.32), (x_enc, y_f + 0.37),
          label=r'$m_f \odot \mathbf{x}_f$', label_offset=(0.0, 0.08), label_size=7)

    # Latents
    x_z = 4.35
    sub_box(ax, (x_z, y_e + 0.05), 0.85, 0.55, r'Latent $\mathbf{z}_e$',
            '#9BBFC9', fontsize=8)
    sub_box(ax, (x_z, y_f + 0.05), 0.85, 0.55, r'Latent $\mathbf{z}_f$',
            '#D9A69B', fontsize=8)
    arrow(ax, (x_enc + w_enc, y_e + 0.37), (x_z, y_e + 0.32))
    arrow(ax, (x_enc + w_enc, y_f + 0.37), (x_z, y_f + 0.32))

    # Concat
    x_cat = 5.5
    ax.add_patch(FancyBboxPatch((x_cat, 2.45), 1.0, 0.65,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=COLORS['fusion'], edgecolor=COLORS['fusion'], zorder=3))
    ax.text(x_cat + 0.5, 2.775, 'Concat\n$[\\mathbf{z}_e; \\mathbf{z}_f]$',
            ha='center', va='center', fontsize=8, color='white', weight='bold')
    arrow(ax, (x_z + 0.85, y_e + 0.32), (x_cat, 2.775))
    arrow(ax, (x_z + 0.85, y_f + 0.32), (x_cat, 2.775))

    # Classifier
    x_cls = 6.8
    sub_box(ax, (x_cls, 2.4), 1.05, 0.75,
            'Classifier\n$h$\n(2-layer MLP)',
            COLORS['fusion'], fontsize=8, bold=True)
    arrow(ax, (x_cat + 1.0, 2.775), (x_cls, 2.775))

    # Output
    x_out = 6.95
    sub_box(ax, (x_out, 0.95), 0.8, 0.6,
            r'Output $\hat{\mathbf{y}}$',
            COLORS['output'], fontsize=8, bold=True)
    arrow(ax, (x_cls + 0.525, 2.4), (x_out + 0.4, 1.55))

    # Side annotations
    ax.text(0.25, 4.15, 'Train-time:', fontsize=9, weight='bold', color=COLORS['text'])
    ax.text(0.25, 3.9, r'Randomly set $m_e=0$ or $m_f=0$ with probability $p=0.2$',
            fontsize=8, color=COLORS['text'])
    ax.text(0.25, 1.95, 'Test-time:', fontsize=9, weight='bold', color=COLORS['text'])
    ax.text(0.25, 1.7, 'Missing modality is zero-masked;\nno retraining or imputation.',
            fontsize=8, color=COLORS['text'])

    # Legend
    lx, ly = 5.3, 0.22
    legend_items = [
        (COLORS['eeg'], 'EEG'),
        (COLORS['fnirs'], 'fNIRS'),
        (COLORS['fusion'], 'Fusion'),
        (COLORS['output'], 'Prediction'),
    ]
    for i, (c, label) in enumerate(legend_items):
        ax.add_patch(FancyBboxPatch((lx + i * 0.95, ly), 0.16, 0.16,
                                    boxstyle="round,pad=0.02,rounding_size=0.03",
                                    facecolor=c, edgecolor='none'))
        ax.text(lx + i * 0.95 + 0.22, ly + 0.08, label, fontsize=8, va='center')

    plt.tight_layout()
    out_pdf = OUT_DIR / 'model_architecture_v1.pdf'
    out_png = OUT_DIR / 'model_architecture_v1.png'
    fig.savefig(out_pdf, bbox_inches='tight', facecolor='white', dpi=300)
    fig.savefig(out_png, bbox_inches='tight', facecolor='white', dpi=150)
    print('Saved', out_pdf, out_png)
    plt.close(fig)


if __name__ == '__main__':
    draw_framework_figure()
    draw_architecture_figure()
