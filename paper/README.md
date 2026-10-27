# Manuscript for Sensors (MDPI)

`main.tex` uses the MDPI template in `Definitions/`. Every number in the tables and figures is
generated from the committed run outputs by `make_tables.py` and `make_figures.py`.

Build: `./build.sh` (regenerates figures and tables, then compiles `main.pdf`).

## Do not upload
- `preview_tex/`: local stubs for `bbm` and `verse`, which are missing from this machine's
  TeX Live 2023, plus PDF conversions of the MDPI logos. MDPI's build system has the real packages.
- `*.png` previews in `figures/`, `build.log` and other LaTeX build files.

## Before submission
- [ ] Repository URL in the Data Availability Statement
- [ ] Confirm the AI-use statement in the Acknowledgments
- [ ] Add DOIs to the references (MDPI asks for them where available)
- [ ] All authors read and approve the manuscript
