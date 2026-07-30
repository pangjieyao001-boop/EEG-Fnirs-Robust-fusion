#!/usr/bin/env bash
# Run the P0 gated robust-fusion experiments sequentially on CPU.
# This avoids the memory pressure seen when running two CPU LOSO jobs
# concurrently on a 16 GB Apple Silicon Mac.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PY="$PROJECT_DIR/../.venv-research/bin/python"
EVAL="$PROJECT_DIR/src/models/evaluate.py"
DATA="$PROJECT_DIR/data/processed/refed_features_v1"

export PYTHONUNBUFFERED=1

COMMON_ARGS="--data-dir $DATA --epochs 200 --batch-size 256 --patience 20 --seed 42 --device cpu --resume"

echo "===== 1. Gated robust fusion / classification ====="
$PY $EVAL $COMMON_ARGS \
  --model robust_fusion \
  --task classification \
  --modality-dropout 0.2 \
  --output-dir "$PROJECT_DIR/experiments/cls_robust_fusion_v2"

echo "===== 2. Gated robust fusion / regression ====="
$PY $EVAL $COMMON_ARGS \
  --model robust_fusion \
  --task regression \
  --modality-dropout 0.2 \
  --output-dir "$PROJECT_DIR/experiments/reg_robust_fusion_v2"

echo "===== 3. Concat ablation / classification ====="
$PY $EVAL $COMMON_ARGS \
  --model robust_fusion_concat \
  --task classification \
  --modality-dropout 0.2 \
  --output-dir "$PROJECT_DIR/experiments/cls_robust_fusion_concat"

echo "===== 4. Concat ablation / regression ====="
$PY $EVAL $COMMON_ARGS \
  --model robust_fusion_concat \
  --task regression \
  --modality-dropout 0.2 \
  --output-dir "$PROJECT_DIR/experiments/reg_robust_fusion_concat"

echo "Gated experiments complete. Results are in experiments/*_robust_fusion_v2 and experiments/*_robust_fusion_concat."
