#!/usr/bin/env bash
# Monitor the concat-ablation classification run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PY="$PROJECT_DIR/../.venv-research/bin/python"

"$PY" "$PROJECT_DIR/scripts/monitor_experiment.py" \
  "$PROJECT_DIR/experiments/cls_robust_fusion_concat" \
  --log /tmp/cls_robust_fusion_concat.log \
  --tail 20 \
  "$@"
