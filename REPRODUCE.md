# Reproducing the manuscript

Paper: *Pretraining for Differentially Private Federated Intrusion Detection in IoT: A Leakage-Controlled Evaluation*
Every table and figure is generated from per-run result files by scripts in this repository.

## 1. Environment
Python 3.12; `pip install -r requirements-lock.txt` (torch 2.10.0, opacus 1.5.4, scikit-learn 1.8.0, scipy 1.17.1,
numpy 2.4.3, pandas 3.0.1, matplotlib 3.10.8, pytest 8.3.5). CPU is enough; all runs use one thread per process.
LaTeX: a full TeX Live (the MDPI class needs `bbm` and `verse`; `paper/preview_tex/` only stubs them for local preview).

Environment variables: `PY` (interpreter used by the `.sh` scripts, default `python`), `FEDCSSL_RAW_ROOT` (raw datasets, default `data/raw`), `FEDCSSL_LEGACY_ROOT` (original study's processed arrays, default `legacy`; only needed for the split diagnostic and legacy comparisons).

## 2. Data (not redistributed)
Obtain the releases from their authors and check the SHA-256 hashes in `reports/final_audit/dataset_provenance.md`:
- **TON-IoT** (UNSW Canberra): `Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv` (211,043 records).
- **Bot-IoT** (UNSW Canberra): the 74 CSV files of the full dataset.
- **Edge-IIoTset** (Ferrag et al.): `Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv`.
Set `RAW_ROOT` in `data_prep/prepare_clean.py` to the folder holding them.

## 3. Pipeline
| Step | Command | Output |
|---|---|---|
| Clean data | `python data_prep/prepare_clean.py --dataset all` | `data_clean/`, `reports/data_cleaning_*.json` |
| Split diagnostic | `python data_prep/split_diagnostic.py` | Table 2 source |
| Self-supervised grids | `python run_grid.py --datasets edgeiiot toniot botiot --seeds 0-9`; `./run_followup.sh`; confirmatory: see `reports/PREDECLARED_confirmatory.md` | `outputs/` |
| Public pilot | `python run_public_pilot.py` | `outputs_public/` |
| Public tests (corrected) | `python run_public_confirm.py --preprocess public`; `python run_public_srcip.py --preprocess public` | `outputs_public_*_v2/` |
| Exploratory | `./run_exploratory.sh`; `python scripts/measure_costs.py` | `outputs/…fed_mfr*`, `outputs_probe/`, `outputs_alpha/` |
| Decisions | `python evaluate_followup.py`, `evaluate_confirmatory.py`, `evaluate_public_pilot.py`, `evaluate_public_confirm.py v2`, `evaluate_public_srcip.py v2` | `reports/*decision*` |
| Analyses | `python analyze_corrected.py`; `python analyze_exploratory.py` | summaries |
| Table 19 inputs | `python scripts/regenerate_table10.py`; `python scripts/table10_audit.py` | `results/table10_rerun/`, `reports/final_audit/table10_*` |
| Privacy budgets | `python scripts/reconcile_accounting.py` | `reports/final_audit/accountant_reconciliation.csv` |
| Unseen source hosts (Section 7.6) | `python experiments/machine_disjoint/split.py`; `python experiments/machine_disjoint/run.py --workers 16`; `python experiments/machine_disjoint/analyze.py`; `python experiments/machine_disjoint/make_figure.py` | `experiments/machine_disjoint/split_manifest.json`, `results/machine_disjoint/`, `reports/machine_disjoint/`, Table 18 via `paper/make_tables.py` |
| Bot-IoT correction v1 (Appendix B.1) | `python data_prep/prepare_clean.py --dataset botiot`; `./run_correction_botiot.sh`; then the Decisions/Analyses rows above; `python experiments/botiot_column_audit.py`; `python experiments/botiot_old_vs_corrected.py` | `reports/CORRECTION_botiot_label_leak_v1.md`, `reports/botiot_*`, `archive/botiot_leaky/` (old outputs) |
| Paper | `paper/build.sh` | `paper/main.pdf`, `paper/main_reading.pdf` |
| Tests | `python -m pytest tests` | — |

**Superseded result folders (kept for comparison only).** `outputs_public_confirm/` and `outputs_public_srcip/` hold
the original public-data runs, whose column selection and imputation used private records; they are kept only for the
original-versus-corrected comparison of Appendix B.3 (Table A3). Every reported public-data result uses the corrected
`outputs_public_confirm_v2/` and `outputs_public_srcip_v2/`. `outputs_public/` holds the public-pretraining pilot, run with
the original preprocessing and reported as such in Section 7.1 (outside the guarantee, Section 3).

Full grids take about 10 CPU-hours on 16 workers; runners skip runs whose result file exists.
Representative check without the full grids: `python scripts/reproduce_check.py` re-executes four stored runs.

## 4. Sampling-step compatibility
`fedcssl.train.HP["exact_steps"]` is `False` by default, which is the behaviour used for every reported result:
the Poisson sampler runs ⌊1/q⌋ batches per epoch (Opacus), one fewer than ⌈m/64⌉ for 98 of 15,900 client-runs
(80 of 21,000 in the runs added in the JCP revision) because of floating point. Setting it to `True` runs exactly ⌈m/64⌉ steps with integer arithmetic and does **not**
reproduce the paper's numbers. Privacy accounting counts executed steps in both modes.

## 5. Known limitations
See the Limitations section of the paper and `reports/final_audit/final_report.md`: guarantee over the cleaned
benchmark, conditional guarantee for self-supervised pretraining, record-level (not host-level) guarantee, test sets
not machine-disjoint except in the unseen-host evaluation, thresholds calibrated on half of each benchmark's test set
(a post-review analysis, not a new holdout; rule P bounds the FPR on the calibration half only), binary task,
workstation-only cost measurements.

## 6. JCP revision, round 1 (plan `reports/PREDECLARED_revision_r1.md`, commit 0991dd7, 2026-12-03 13:31 UTC)
The plan was committed before any revision run; deviations are listed in Appendix C of the manuscript and in
`reports/revision_r1/NETFLOW_PROVENANCE.md`. Each command below is the one used for the reported results; runners skip
existing result files. `W` is the number of worker processes. Results go to `results/revision_r1/` and summaries to
`reports/revision_r1/`.

| Part | Command | Output |
|---|---|---|
| Calibration/evaluation split (written once, before any threshold) | `python scripts/revision_r1/threshold_split.py` | `reports/revision_r1/threshold_split.npz` |
| A, B2: self-supervised at σ=1 (re-execution with scores), ε=8 and ε=3, SCARF | `PY=python W=14 ./run_revision_partA.sh` | `results/revision_r1/reexec_table7/`, `results/revision_r1/ssl/` |
| C: tuning on public data, then tuned runs | `python scripts/revision_r1/tuning.py --phase proxy`; `--phase select`; `--phase final` | `results/revision_r1/tuning/`, `reports/revision_r1/tuning_selection.json` |
| F1: clients, participation, feature skew | `python scripts/revision_r1/sensitivity.py --workers 18` | `results/revision_r1/sensitivity/` |
| F2: unseen hosts, seeds 505-509 | `python experiments/machine_disjoint/run.py --seeds 505-509 --workers 14` | `results/machine_disjoint/runs/` |
| G: client-level DP (exploratory) | `python scripts/revision_r1/client_level.py --workers 10` | `results/revision_r1/client_level/` |
| D: NetFlow cleaning (data from `NETFLOW_PROVENANCE.md`) | `python data_prep/prepare_netflow.py --name nf_botiot_v3 --csv <dir>/NF-BoT-IoT-v3.csv --chunk 500000`; `python data_prep/prepare_netflow.py --name nf_toniot_v3 --csv <dir>/NF-ToN-IoT-v3.csv --chunk 500000 --attack-keep 1` | `data_netflow/` (not redistributed) |
| D: cross-dataset runs | `python scripts/revision_r1/netflow_run.py --workers 10` | `results/revision_r1/netflow/` |
| Parts C, F1, F2 and G in sequence (as run) | `PY=python W=14 ./run_revision_queue.sh` | as above |

Analyses (read stored results only; no training):

| Analysis | Command | Output in `reports/revision_r1/` |
|---|---|---|
| Calibrated operational metrics (B1) | `python scripts/revision_r1/analyze_operational.py` | `operational_calibrated.json/.md` |
| Calibrated thresholds on unseen hosts | `python scripts/revision_r1/unseen_calibrated.py` | `unseen_calibrated.json` |
| Rule P: calibration- vs evaluation-half FPR | `python scripts/revision_r1/rule_p_fpr.py` | `rule_p_fpr.json` |
| Self-supervised families, warm-up with calibration, bootstrap (A, B2, E) | `python scripts/revision_r1/analyze_ssl.py` (`--only-b2` for σ=1 only) | `ssl_decision.json/.md`, `ssl_decision_b2.json/.md` |
| Tuned family (C) | `python scripts/revision_r1/analyze_tuning.py` | `tuning_decision.json/.md` |
| Sensitivity and cross-dataset (F1, D) | `python scripts/revision_r1/analyze_final.py` | `sensitivity.json`, `external.json` |
| Unseen hosts with 5 and 10 seeds (F2) | `python scripts/revision_r1/analyze_unseen.py` | `unseen_seeds.json` |
| Wilcoxon/bootstrap agreement (E) | `python scripts/revision_r1/analyze_robustness.py` | `robustness.json` |
| Host flows and group privacy (G) | `python scripts/revision_r1/host_flows.py` | `host_flows.json` |
| Client-level summary (G) | `python scripts/revision_r1/summarize_client_level.py` | `client_level.json` |
| NetFlow separability and overlap | `python scripts/revision_r1/netflow_feature_scan.py` | `netflow_feature_scan.json` |
| Revision tables | `PYTHONPATH=. python paper/make_tables_r1.py` (run by `paper/build.sh`) | `paper/tables/` |
| Claim checks | `python -m pytest tests/test_revision_r1_claims.py` | — |

The revision experiments take several CPU-hours on 14-18 workers; the analyses take minutes.
