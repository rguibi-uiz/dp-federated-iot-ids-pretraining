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
| Table 10 inputs | `python scripts/regenerate_table10.py`; `python scripts/table10_audit.py` | `results/table10_rerun/`, `reports/final_audit/table10_*` |
| Privacy budgets | `python scripts/reconcile_accounting.py` | `reports/final_audit/accountant_reconciliation.csv` |
| Unseen source hosts (Section 7.5) | `python experiments/machine_disjoint/split.py`; `python experiments/machine_disjoint/run.py --workers 16`; `python experiments/machine_disjoint/analyze.py`; `python experiments/machine_disjoint/make_figure.py` | `experiments/machine_disjoint/split_manifest.json`, `results/machine_disjoint/`, `reports/machine_disjoint/`, Table 10 via `paper/make_tables.py` |
| Bot-IoT correction v1 (Section 4.2, Appendix C) | `python data_prep/prepare_clean.py --dataset botiot`; `./run_correction_botiot.sh`; then the Decisions/Analyses rows above; `python experiments/botiot_column_audit.py`; `python experiments/botiot_old_vs_corrected.py` | `reports/CORRECTION_botiot_label_leak_v1.md`, `reports/botiot_*`, `archive/botiot_leaky/` (old outputs) |
| Paper | `paper/build.sh` | `paper/main.pdf`, `paper/main_reading.pdf` |
| Tests | `python -m pytest tests` | — |

Full grids take about 10 CPU-hours on 16 workers; runners skip runs whose result file exists.
Representative check without the full grids: `python scripts/reproduce_check.py` re-executes four stored runs.

## 4. Sampling-step compatibility
`fedcssl.train.HP["exact_steps"]` is `False` by default, which is the behaviour used for every reported result:
the Poisson sampler runs ⌊1/q⌋ batches per epoch (Opacus), one fewer than ⌈m/64⌉ for 98 of 15,900 client-runs
because of floating point. Setting it to `True` runs exactly ⌈m/64⌉ steps with integer arithmetic and does **not**
reproduce the paper's numbers. Privacy accounting counts executed steps in both modes.

## 5. Known limitations
See the Limitations section of the paper and `reports/final_audit/final_report.md`: guarantee over the cleaned
benchmark, conditional guarantee for self-supervised pretraining, benchmark-derived public pools, test sets not
machine-disjoint, uncalibrated threshold, binary task, workstation-only cost measurements.
