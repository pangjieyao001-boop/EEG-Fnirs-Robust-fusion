#!/usr/bin/env bash
# Convenience script for ENTER cross-dataset validation.
# Requires ENTER data to be downloaded and placed in data/raw/enter/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PYTHON="$PROJECT_DIR/../.venv-research/bin/python"

cd "$PROJECT_DIR"

echo "==> Preprocessing ENTER data ..."
"$PYTHON" src/data/preprocess_enter.py \
  --raw-dir data/raw/enter \
  --output-dir data/processed/enter_features_v1

echo "==> ENTER classification (robust fusion with gating) ..."
"$PYTHON" src/models/evaluate.py \
  --data-dir data/processed/enter_features_v1 \
  --output-dir experiments/enter_cls_robust_fusion \
  --model robust_fusion \
  --task classification \
  --modality-dropout 0.2

echo "==> ENTER regression (robust fusion with gating) ..."
"$PYTHON" src/models/evaluate.py \
  --data-dir data/processed/enter_features_v1 \
  --output-dir experiments/enter_reg_robust_fusion \
  --model robust_fusion \
  --task regression \
  --modality-dropout 0.2

echo "==> ENTER classification ablation (robust fusion without gating) ..."
"$PYTHON" src/models/evaluate.py \
  --data-dir data/processed/enter_features_v1 \
  --output-dir experiments/enter_cls_robust_fusion_concat \
  --model robust_fusion_concat \
  --task classification \
  --modality-dropout 0.2

echo "==> Done. Results are in experiments/enter_*/summary.json"
