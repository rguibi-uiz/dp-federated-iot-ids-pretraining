# LaTeX quality audit

- Build: `paper/build.sh` (regenerates figures and tables, then pdflatex + bibtex ×3) → `main.pdf` and
  `main_reading.pdf`, 18 pages, 0 errors, 0 undefined references or citations, 0 overfull boxes.
- Local-only stubs in `paper/preview_tex/` replace `bbm` and `verse`, which are missing from this TeX Live 2023;
  MDPI builds with the real packages. Do not upload `preview_tex/`.
- Every figure and table label is referenced (`tests/test_manuscript.py`). Tables are generated from data;
  wide tables span the MDPI full width; figures are vector PDFs; palette validated for colour-vision deficiency.
- Abstract: 194 words (Sensors limit about 200).
- Open placeholders: repository URL (Data Availability). The header/footer DOI and dates are MDPI template
  defaults in "submit" mode and are replaced by the editorial office.
- References: 81 entries in `refs.bib`, 48 cited; DOIs present only for the authors' own papers and some inherited entries;
  MDPI asks for DOIs where available (`literature_audit.md`).
