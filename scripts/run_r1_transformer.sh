#!/usr/bin/env bash
# R1: cross-modal transformer baseline LOSO experiments (REFED, classification).
# Model: CrossModalTransformerFusion with d_model=64, num_layers=2, ff=128
# (~68k params, parameter-matched to the 142k reference MLP) — set in
# evaluate.py build_model. batch-size 1024 for CPU throughput (documented
# deviation from the main experiments' 256).
# 1) transformer_fusion with modality-dropout 0.0 -> does a deep attention
#    model also collapse under missing fNIRS?
# 2) same model with modality-dropout 0.2 -> does train-time modality dropout
#    rescue the deep model (backbone-agnostic robustness)?
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PYTHON="$PROJECT_DIR/../.venv-research/bin/python"

cd "$PROJECT_DIR"

for spec in "0.0:cls_transformer_fusion" "0.2:cls_transformer_fusion_md02"; do
  p="${spec%%:*}"
  out="experiments/${spec##*:}"
  echo "=== transformer_fusion, modality-dropout $p -> $out ==="
  "$PYTHON" src/models/evaluate.py \
    --data-dir data/processed/refed_features_v1 \
    --output-dir "$out" \
    --model transformer_fusion \
    --task classification \
    --modality-dropout "$p" \
    --epochs 200 --batch-size 1024 --patience 20 \
    --device cpu \
    --resume
done

echo "==> R1 transformer experiments complete."
