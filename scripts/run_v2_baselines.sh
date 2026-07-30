#!/usr/bin/env bash
# Re-run all Table I/II baselines with the v2 configuration
# (epochs=200, batch-size=256, patience=20, device=cpu) so the whole
# main table shares a single training configuration.
# Original baselines used the v1 config (epochs=100, batch-size=512, patience=15).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PYTHON="$PROJECT_DIR/../.venv-research/bin/python"

cd "$PROJECT_DIR"

for task in classification regression; do
  prefix=$([ "$task" = classification ] && echo cls || echo reg)
  for model in eeg fnirs early_fusion two_tower masked_early_fusion late_fusion; do
    out="experiments/${prefix}_${model}_v2"
    echo "=== $task / $model -> $out ==="
    "$PYTHON" src/models/evaluate.py \
      --data-dir data/processed/refed_features_v1 \
      --output-dir "$out" \
      --model "$model" \
      --task "$task" \
      --modality-dropout 0.2 \
      --epochs 200 --batch-size 256 --patience 20 \
      --device cpu \
      --resume
  done
done

echo "==> v2 baseline rerun complete."
