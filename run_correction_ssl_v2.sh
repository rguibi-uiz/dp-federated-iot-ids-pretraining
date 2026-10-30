#!/bin/bash
# Correction v2 (reports/CORRECTION_ssl_preprocessing_v2.md): rerun every self-supervised-family run with preprocessing
# fitted on the unlabeled pools (fedcssl.data.build_clients default). Runners skip existing outputs (resumable).
set -e
PY=${PY:-python}
W=16
DS="edgeiiot toniot botiot"
$PY -W ignore run_grid.py --datasets $DS --seeds 0-9 --workers $W
for lf in 0.05 0.1; do
  $PY -W ignore run_grid.py --datasets $DS --seeds 0-9 --workers $W --label-frac $lf --methods fedavg fed_cssl fedavg_dp fed_cssl_dp
done
for lf in 0.05 0.1 0.2; do
  $PY -W ignore run_grid.py --datasets $DS --seeds 0-9 --workers $W --label-frac $lf --methods fed_cssl_dp --warmups 5,10
done
$PY -W ignore run_grid.py --datasets $DS --seeds 100-129 --workers $W --label-frac 0.05 --methods fedavg_dp fed_cssl_dp --warmups 5
$PY -W ignore run_grid.py --datasets $DS --seeds 0-9 --workers $W --methods fed_mfr_dp --warmups none,5
$PY -W ignore run_linear_probe.py --workers $W
