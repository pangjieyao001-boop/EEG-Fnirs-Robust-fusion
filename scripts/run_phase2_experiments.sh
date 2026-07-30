#!/usr/bin/env bash
# Phase 2 experiments: new baselines and modality-dropout ablation.
set -euo pipefail

PROJECT=/Users/pangjieyao/Desktop/Scientific-agent-skills/research-project
PY=/Users/pangjieyao/Desktop/Scientific-agent-skills/.venv-research/bin/python
EVAL="$PROJECT/src/models/evaluate.py"
DATA="$PROJECT/data/processed/refed_features_v1"
export PYTHONUNBUFFERED=1

COMMON_ARGS="--data-dir $DATA --epochs 100 --batch-size 512 --patience 15 --seed 42 --resume"

# -----------------------------------------------------------------------------
# 1. New baselines (classification + regression)
# -----------------------------------------------------------------------------
for task in classification regression; do
    if [ "$task" = "classification" ]; then prefix="cls"; else prefix="reg"; fi
    echo "===== two_tower / $task ====="
    $PY $EVAL $COMMON_ARGS --model two_tower --task $task \
        --output-dir "$PROJECT/experiments/${prefix}_two_tower"

    echo "===== masked_early_fusion / $task ====="
    $PY $EVAL $COMMON_ARGS --model masked_early_fusion --task $task \
        --modality-dropout 0.2 \
        --output-dir "$PROJECT/experiments/${prefix}_masked_early_fusion"

    echo "===== late_fusion / $task ====="
    $PY $EVAL $COMMON_ARGS --model late_fusion --task $task \
        --output-dir "$PROJECT/experiments/${prefix}_late_fusion"
done

# -----------------------------------------------------------------------------
# 2. Modality-dropout ablation for robust_fusion (classification only)
# -----------------------------------------------------------------------------
# NOTE: p=0.5 is intentionally excluded in this run; add it back if needed.
for p in 0.0 0.1 0.2 0.3; do
    tag=$(printf "p%02d" $(echo "$p * 100" | bc | cut -d. -f1))
    echo "===== robust_fusion / classification / modality_dropout=$p ====="
    $PY $EVAL $COMMON_ARGS --model robust_fusion --task classification \
        --modality-dropout $p \
        --output-dir "$PROJECT/experiments/cls_robust_fusion_${tag}"
done

echo "Phase 2 experiments complete."
