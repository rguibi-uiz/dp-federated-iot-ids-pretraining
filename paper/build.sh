#!/bin/bash
# Regenerate figures and tables from the run outputs, then build main.pdf.
# preview_tex/ only replaces packages missing from this machine's TeX Live; MDPI builds without it.
set -e
cd "$(dirname "$0")/.."
PY=/home/rguibi/researchs/fed_cssl_dp/pyvenv/bin/python
$PY paper/make_figures.py
PYTHONPATH=. $PY paper/make_tables.py
cd paper
export TEXINPUTS=./preview_tex//:
pdflatex -interaction=nonstopmode main.tex > build.log
bibtex main >> build.log
pdflatex -interaction=nonstopmode main.tex >> build.log
pdflatex -interaction=nonstopmode main.tex >> build.log
grep -E '^! |Overfull|undefined' main.log || echo "build clean: $(pdfinfo main.pdf | grep Pages)"
