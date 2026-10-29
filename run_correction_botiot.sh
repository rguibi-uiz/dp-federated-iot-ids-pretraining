#!/bin/bash
# Correction v1 (reports/CORRECTION_botiot_label_leak_v1.md): rerun every Bot-IoT experiment on the rebuilt data.
# Runners skip existing outputs, so only the (archived, hence missing) Bot-IoT runs execute.
set -e
PY=${PY:-python}
W=16
# Main grid (lf 0.2), follow-up, confirmatory, masked reconstruction
$PY -W ignore run_grid.py --datasets botiot --seeds 0-9 --workers $W
for lf in 0.05 0.1; do
  $PY -W ignore run_grid.py --datasets botiot --seeds 0-9 --workers $W --label-frac $lf --methods fedavg fed_cssl fedavg_dp fed_cssl_dp
done
for lf in 0.05 0.1 0.2; do
  $PY -W ignore run_grid.py --datasets botiot --seeds 0-9 --workers $W --label-frac $lf --methods fed_cssl_dp --warmups 5,10
done
$PY -W ignore run_grid.py --datasets botiot --seeds 100-129 --workers $W --label-frac 0.05 --methods fedavg_dp fed_cssl_dp --warmups 5
$PY -W ignore run_grid.py --datasets botiot --seeds 0-9 --workers $W --methods fed_mfr_dp --warmups none,5
# Linear probe, public pretraining (legacy and corrected preprocessing; random and source-IP pools)
$PY -W ignore run_linear_probe.py --workers $W
$PY -W ignore run_public_confirm.py --workers $W --preprocess legacy
$PY -W ignore run_public_confirm.py --workers $W --preprocess public
$PY -W ignore run_public_srcip.py --workers $W --preprocess legacy
$PY -W ignore run_public_srcip.py --workers $W --preprocess public
# Operational re-executions (Table 11 inputs) and machine-disjoint protocol v1 on the corrected data
$PY -W ignore scripts/regenerate_table10.py --workers $W
$PY experiments/machine_disjoint/split.py
$PY experiments/machine_disjoint/duplicate_audit.py
$PY -W ignore experiments/machine_disjoint/run.py --workers $W
$PY scripts/measure_costs.py
