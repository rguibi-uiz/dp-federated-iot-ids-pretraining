#!/bin/bash
# Regenerate figures and tables from the run outputs, then build:
#   main.pdf          submission version (MDPI line numbers, required for review)
#   main_reading.pdf  same document without line numbers, for reading only
# preview_tex/ only replaces packages missing from this machine's TeX Live; MDPI builds without it.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY paper/make_figures.py
PYTHONPATH=. $PY paper/make_tables.py
cd paper
export TEXINPUTS=./preview_tex//:
build() {  # $1 = job name, $2 = TeX input
  pdflatex -interaction=nonstopmode -jobname="$1" "$2" > "build_$1.log"
  bibtex "$1" >> "build_$1.log"
  pdflatex -interaction=nonstopmode -jobname="$1" "$2" >> "build_$1.log"
  pdflatex -interaction=nonstopmode -jobname="$1" "$2" >> "build_$1.log"
  grep -E '^! |Overfull|undefined' "$1.log" || echo "$1: build clean, $(pdfinfo "$1.pdf" | grep Pages)"
}
build main main.tex
build main_reading '\AtBeginDocument{\AfterEndPreamble{\nolinenumbers}}\input{main.tex}'  # after the class's own \linenumbers hook
