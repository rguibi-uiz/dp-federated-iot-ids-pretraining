#!/bin/bash
# Pre-declared follow-up grid (reports/PREDECLARED_followup.md).
set -e
PY=/home/rguibi/researchs/fed_cssl_dp/pyvenv/bin/python
DS="edgeiiot toniot botiot"
for lf in 0.05 0.1; do
  $PY -W ignore run_grid.py --datasets $DS --seeds 0-9 --workers 16 --label-frac $lf \
      --methods fedavg fed_cssl fedavg_dp fed_cssl_dp
done
for lf in 0.05 0.1 0.2; do
  $PY -W ignore run_grid.py --datasets $DS --seeds 0-9 --workers 16 --label-frac $lf \
      --methods fed_cssl_dp --warmups 5,10
done
