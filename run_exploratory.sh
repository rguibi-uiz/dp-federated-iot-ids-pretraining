#!/bin/bash
# Exploratory runs E1-E3 (reports/PLAN_2026-10-27_audit_corrections.md). Not confirmatory.
set -e
PY=/home/rguibi/researchs/fed_cssl_dp/pyvenv/bin/python
$PY -W ignore run_grid.py --datasets edgeiiot toniot botiot --seeds 0-9 --methods fed_mfr_dp --warmups none,5 --workers 16
$PY -W ignore run_linear_probe.py --workers 16
$PY -W ignore run_alpha.py --workers 16
