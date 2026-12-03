#!/bin/bash
# Revision R1, Parts A and B2 (reports/PREDECLARED_revision_r1.md). Runners skip existing outputs.
set -e
PY=${PY:-python}
W=${W:-14}
R=results/revision_r1
# B2: re-execution of Table 7 (sigma = 1) with per-record scores; must reproduce outputs/ exactly
$PY -W ignore run_grid.py --datasets edgeiiot toniot botiot --seeds 100-129 --label-frac 0.05 --methods fedavg_dp fed_cssl_dp --warmups 5 --save-scores --out-root $R/reexec_table7 --workers $W
# A2: warm-up confirmation at calibrated epsilon
for e in 8 3; do
  $PY -W ignore run_grid.py --datasets edgeiiot toniot botiot --seeds 100-129 --label-frac 0.05 --methods fedavg_dp fed_cssl_dp --warmups 5 --target-eps $e --save-scores --out-root $R/ssl --workers $W
done
# A1: main comparison at calibrated epsilon (+ SCARF at sigma = 1 for Table 6)
for e in 8 3; do
  $PY -W ignore run_grid.py --datasets edgeiiot toniot botiot --seeds 0-9 --label-frac 0.2 --methods fedavg_dp fed_cssl_dp fed_mfr_dp fed_scarf_dp --warmups none,5 --target-eps $e --save-scores --out-root $R/ssl --workers $W
done
$PY -W ignore run_grid.py --datasets edgeiiot toniot botiot --seeds 0-9 --label-frac 0.2 --methods fed_scarf_dp --warmups none,5 --sigma 1 --save-scores --out-root $R/ssl --workers $W
echo PART_A_DONE
