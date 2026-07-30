<div align="center">

<img src="figures/readme/graphical_abstract.png" alt="Graphical abstract" width="720"/>

# Robust Multimodal Emotion Recognition via EEG-fNIRS Fusion with Missing-Modality Resilience

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: REFED](https://img.shields.io/badge/dataset-REFED%20(NeurIPS%202025)-purple.svg)](https://openreview.net/forum?id=C4IqLzavel)

**The first systematic missing-modality robustness benchmark on the REFED EEG-fNIRS emotion dataset — and the design principle it reveals.**

Jieyao Pang · School of Data Science, Lingnan University · JieyaoPang@163.com

</div>

---

## Why This Matters

Hybrid EEG-fNIRS affective brain–computer interfaces (aBCIs) are typically developed under the assumption that **both modalities are always available**. In the real world, this assumption fails constantly: electrodes loosen, motion corrupts signals, ambient light blinds fNIRS optodes. When a modality drops out, fusion models that entangled the two modalities collapse — and the classic remedies (imputation, generative reconstruction, test-time adaptation) charge a price wearable devices cannot pay in parameters, latency, or retraining.

This repository asks a simple question with a rigorous protocol: **which design choices actually keep an EEG-fNIRS emotion recognizer alive when a modality disappears?**

## Key Findings

Across **eight fusion designs** evaluated under an identical leave-one-subject-out (LOSO) protocol — structured whole-modality removal, graded random missingness, channel-level dropout, classification + regression, and a second dataset (ENTER, 50 subjects) — four findings emerge:

1. **Collapse is universal.** Removing fNIRS at test time costs early fusion a third of its performance (Macro F1 0.421 → 0.320); a two-tower model without dropout collapses further (0.296); a joint-attention **transformer collapses catastrophically (0.088)** — significantly below even feature concatenation.
2. **Train-time modality dropout is a free fix.** It significantly rescues *every* architecture tested, at no measurable full-modality cost and with zero inference overhead — missing inputs are simply zero-masked at test time.
3. **Dropout is necessary but not sufficient.** Near-complete recovery (Macro F1 **0.461**, on par with the full-modality score) additionally requires **structural decoupling**: modality-specific encoders. A dropout-rescued transformer only matches early fusion (0.274).
4. **Resilience ≠ one design.** Masked-input and late-fusion variants are comparably robust, but only the two-tower design learns cross-modal interactions during training.

A direct comparison with **reconstruction-based imputation** (~800 k auxiliary parameters, two generator trainings per fold) shows our zero-overhead approach achieves statistically indistinguishable robustness (0.430 vs. 0.461, *p* = 0.79).

<div align="center">
<img src="figures/readme/figure9_deep_baseline.png" alt="Deep baseline analysis" width="900"/>
<br/><em>(a) Collapse and rescue across architectures. (b) Design space of all ten models — points on the diagonal suffer no degradation.</em>
</div>

## Results at a Glance (REFED, 32-subject LOSO, Macro F1)

| Model | Both available | EEG missing | fNIRS missing |
|---|---|---|---|
| Majority class | 0.348 | – | – |
| EEG-only | 0.462 | 0.498* | 0.462 |
| fNIRS-only | 0.397 | 0.397 | 0.010 |
| Early fusion | 0.421 | 0.407 | 0.320 |
| Early fusion + reconstruction | 0.421 | 0.386 | 0.430 |
| Two-tower (no dropout) | 0.448 | 0.474 | 0.296 |
| Masked early fusion | 0.435 | 0.385 | 0.462 |
| Late fusion | 0.469 | 0.470 | 0.446 |
| Transformer (no dropout) | 0.424 | 0.431 | **0.088** |
| Transformer + dropout | 0.421 | 0.404 | 0.274 |
| **Robust fusion (concat)** | 0.461 | 0.428 | 0.456 |
| **Robust fusion (gated, reference)** | 0.445 | 0.422 | **0.461** |

\* Degenerate constant-predictor behavior — see manuscript for discussion. Headline comparisons are Holm-corrected paired Wilcoxon tests (fNIRS-missing vs. early fusion: adjusted *p* = 1.4 × 10⁻⁵, effect size *r* = 0.81), replicated across three random seeds (fNIRS-missing F1 stable at 0.459–0.462).

<div align="center">
<img src="figures/readme/figure3_cls_robustness.png" alt="Robustness curves" width="900"/>
<br/><em>Degradation under random modality dropout (left) and structured single-modality removal (right).</em>
</div>

## The Reference Model

A lightweight two-tower MLP with train-time modality dropout (optional cross-modal gating):

- **142 k parameters** — runs at ~1.3 µs per 4-s window on a consumer laptop (CPU)
- **Zero-mask inference** — no retraining, no imputation, no auxiliary networks when a modality disappears
- Validated on **ENTER** (50 subjects): Macro F1 0.656 full-modality, 0.636 with fNIRS missing

<div align="center">
<img src="figures/readme/figure1_framework.png" alt="Framework" width="900"/>
</div>

## Repository Structure

```
├── src/
│   ├── data/                  # REFED & ENTER preprocessing (band-power + hemodynamic features)
│   ├── models/                # All models (MLP family + cross-modal transformer), LOSO engine
│   └── utils/                 # Benchmarking, plotting, table generation
├── scripts/                   # Experiment runners, monitors, statistics, figure scripts
├── figures/                   # All manuscript figures (+ PNGs used in this README)
├── requirements.txt
└── LICENSE                    # MIT
```

> The manuscript is **under review** and is not included in this repository. All code needed to reproduce every number in it is here.

## Quickstart

```bash
# 1. Environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data — REFED is publicly available (see link above)
python scripts/download_refed.py --output-dir data/raw/refed
python src/data/preprocess_refed.py \
    --raw-dir data/raw/refed \
    --output-dir data/processed/refed_features_v1

# 3. Main experiments (LOSO, seed 42)
bash scripts/run_loso_experiments.sh        # baselines + robust fusion
bash scripts/run_v2_baselines.sh            # v2-config baseline suite
bash scripts/run_v2_dropout_ablation.sh     # dropout-rate ablation
bash scripts/run_r1_transformer.sh          # deep attention baseline
python scripts/eval_reconstruction.py       # reconstruction-imputation baseline
python scripts/eval_partial_channels.py     # channel-level missingness
python scripts/stats_r2.py                  # majority baseline, Holm, effect sizes

# 4. Aggregation & figures
python scripts/aggregate_v2_results.py
python scripts/plot_v2_figures.py
python scripts/plot_r1_figures.py
```

Progress monitors for long LOSO runs: `scripts/monitor_v2_rerun.py`, `scripts/monitor_r1.py`, `scripts/monitor_r2_seeds.py`.

## Citation

If you use this code or the REFED missing-modality benchmark, please cite:

```bibtex
@article{pang2026robust,
  title   = {Robust Multimodal Emotion Recognition via {EEG}-f{NIRS} Fusion
             with Missing-Modality Resilience},
  author  = {Pang, Jieyao},
  journal = {Manuscript under review},
  year    = {2026}
}

@inproceedings{ning2025refed,
  title     = {{REFED}: A Subject Real-time Dynamic Labeled {EEG}-f{NIRS}
               Synchronized Recorded Emotion Dataset},
  author    = {Ning, Xiaojun and Wang, Jing and Feng, Zhiyang and Xin, Tianzuo
               and Zhang, Shuo and Zhang, Shaoqi and Lian, Zheng and Ding, Yi
               and Lin, Youfang and Jia, Ziyu},
  booktitle = {NeurIPS Datasets and Benchmarks},
  year      = {2025}
}
```

## License & Contact

Code is released under the [MIT License](LICENSE). The REFED dataset retains its original license from the dataset authors.

Questions or feedback: **Jieyao Pang** — JieyaoPang@163.com
