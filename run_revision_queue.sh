#!/bin/bash
# Revision R1: runs queued after Part A and the tuning proxies (reports/PREDECLARED_revision_r1.md).
PY=${PY:-python}
W=${W:-14}
while pgrep -f run_revision_partA.sh >/dev/null || pgrep -f "tuning.py --phase proxy" >/dev/null; do sleep 60; done
$PY -W ignore scripts/revision_r1/tuning.py --phase select
$PY -W ignore scripts/revision_r1/tuning.py --phase final --workers $W
$PY -W ignore scripts/revision_r1/sensitivity.py --workers $W
(cd experiments/machine_disjoint && cd ../.. && $PY -W ignore experiments/machine_disjoint/run.py --seeds 505-509 --workers $W)
$PY -W ignore scripts/revision_r1/client_level.py --workers 10
echo QUEUE_DONE
