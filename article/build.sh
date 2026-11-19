#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build ../output/pdf
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape -output-directory=build main.tex
BIBINPUTS=.: BSTINPUTS=.: bibtex build/main
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape -output-directory=build main.tex
cp build/main.pdf ../output/pdf/madeira_forecasting_sbc.pdf
