#!/usr/bin/env bash
# Monitor ENTER preprocessing progress.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$PROJECT_DIR/data/processed/enter_features_v1"

echo "ENTER preprocessing progress"
echo "------------------------------"
if [ -d "$OUT_DIR" ]; then
    n=$(ls "$OUT_DIR"/subject_*.npz 2>/dev/null | wc -l | tr -d ' ')
    echo "Subjects processed: $n / 50"
else
    echo "Output directory not created yet"
fi
