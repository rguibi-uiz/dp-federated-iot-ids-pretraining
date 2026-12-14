# Manuscript source

`main.tex` uses the MDPI LaTeX template in `Definitions/`. Every number in the tables and figures is
generated from the committed run outputs by `make_tables.py`, `make_tables_r1.py` and
`make_figures.py`.

Build: `./build.sh` (regenerates figures and tables, then compiles `main.pdf`).

`preview_tex/` holds local stubs for the `bbm` and `verse` packages, used only when they are missing
from the local TeX installation.
