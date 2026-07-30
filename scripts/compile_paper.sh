#!/usr/bin/env bash
# Compile the IEEEtran paper with TinyTeX.
# This script sets the PATH to the local TinyTeX installation,
# runs pdflatex + bibtex + pdflatex x2, and writes paper/main.pdf.

set -euo pipefail

# Add TinyTeX to PATH (adjust if you installed it elsewhere)
export PATH="$PATH:$HOME/Library/TinyTeX/bin/universal-darwin"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_DIR="$SCRIPT_DIR/../paper"

cd "$PAPER_DIR"

echo "==> Cleaning auxiliary files..."
rm -f main.aux main.bbl main.blg main.out main.log

echo "==> Running pdflatex (1/3)..."
pdflatex -interaction=nonstopmode main.tex

echo "==> Running bibtex..."
bibtex main

echo "==> Running pdflatex (2/3)..."
pdflatex -interaction=nonstopmode main.tex

echo "==> Running pdflatex (3/3)..."
pdflatex -interaction=nonstopmode main.tex

echo "==> Done. Output: $PAPER_DIR/main.pdf"
