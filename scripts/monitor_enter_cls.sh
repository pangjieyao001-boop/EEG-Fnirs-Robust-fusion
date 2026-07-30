#!/usr/bin/env bash
# Monitor ENTER classification experiment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PY="$PROJECT_DIR/../.venv-research/bin/python"

"$PY" "$PROJECT_DIR/scripts/monitor_experiment.py" \
  "$PROJECT_DIR/experiments/enter_cls_robust_fusion" \
  --log /tmp/enter_cls_robust_fusion.log \
  --tail 20 \
  "$@"
