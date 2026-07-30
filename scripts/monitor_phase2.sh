#!/usr/bin/env bash
# Wrapper to run the Phase 2 progress monitor.
set -euo pipefail
VENV=/Users/pangjieyao/Desktop/Scientific-agent-skills/.venv-research
"$VENV/bin/python" "$(dirname "$0")/monitor_phase2.py"
