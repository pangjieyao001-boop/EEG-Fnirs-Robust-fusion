#!/usr/bin/env bash
# Re-run the modality-dropout ablation with the v2 configuration
# (epochs=200, batch-size=256, patience=20, device=cpu), matching the
# main-table gated robust-fusion experiments (cls_robust_fusion_v2).
# The original ablation (cls_robust_fusion_p00..p50) used the older
# v1 config (epochs=100, batch-size=512, patience=15) and pre-gating code.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PYTHON="$PROJECT_DIR/../.venv-research/bin/python"

cd "$PROJECT_DIR"

for spec in "0.0:p00" "0.1:p10" "0.2:p20" "0.3:p30" "0.5:p50"; do
  p="${spec%%:*}"
  tag="${spec##*:}"
  out="experiments/cls_robust_fusion_v2_${tag}"
  echo "=== modality-dropout $p -> $out ==="
  "$PYTHON" src/models/evaluate.py \
    --data-dir data/processed/refed_features_v1 \
    --output-dir "$out" \
    --model robust_fusion \
    --task classification \
    --modality-dropout "$p" \
    --epochs 200 --batch-size 256 --patience 20 \
    --device cpu \
    --resume
done

echo "==> v2 dropout ablation complete."
