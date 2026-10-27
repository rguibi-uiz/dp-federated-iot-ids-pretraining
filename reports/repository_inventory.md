# Repository inventory (audit 2026-10-27, branch audit-2026-10-27)

| Area | Location | Role |
|---|---|---|
| Raw data (read-only, outside repo) | `/home/rguibi/researchs/fed_cssl_dp/data/` | Bot-IoT (74 CSV), TON-IoT `train_test_network.csv`, Edge-IIoTset `ML-EdgeIIoT-dataset.csv` |
| Cleaning | `data_prep/prepare_clean.py` → `data_clean/<ds>/` | deduplication before split, balancing, split, train-fitted preprocessing; `Xraw_*` pre-imputation features; `g_*` source IPs |
| Split diagnostic | `data_prep/split_diagnostic.py` | centralized classifiers on three TON-IoT splits |
| Core library | `fedcssl/data.py`, `fedcssl/public.py`, `fedcssl/train.py`, `src/model.py` | partitions, public/private split and preprocessing, DP-SGD federated training, accountants |
| Runners | `run_grid.py`, `run_followup.sh`, `run_public_pilot.py`, `run_public_confirm.py`, `run_public_srcip.py`, `run_linear_probe.py`, `run_alpha.py`, `run_exploratory.sh` | experiment grids (resumable) |
| Outputs (git-ignored) | `outputs/`, `outputs_public*/`, `outputs_probe/`, `outputs_alpha/` | one JSON per run; `*_scores.npy` for corrected public runs |
| Decisions | `evaluate_*.py`, `summarize.py`, `analyze_corrected.py`, `analyze_exploratory.py` | pre-declared rules, summaries, Holm |
| Plans | `reports/PREDECLARED_*.md`, `reports/PLAN_2026-10-27_audit_corrections.md` | committed before their runs (see git log) |
| Manifest | `scripts/build_manifest.py` → `manifests/experiment_manifest.csv` | 2310 runs, dataset hashes, git commit |
| Tests | `tests/` (62 tests) | privacy boundary, accounting, leakage, determinism, statistics, manuscript |
| Manuscript | `paper/main.tex`, `paper/make_tables.py`, `paper/make_figures.py`, `paper/build.sh` | MDPI Sensors template; tables and figures generated from outputs |
| Legacy | `legacy/` | original scripts of the rejected manuscript, reference only |

Environment: Python 3.12 venv `/home/rguibi/researchs/fed_cssl_dp/pyvenv` — torch 2.10.0, opacus 1.5.4, scikit-learn 1.8.0, scipy 1.17.1, numpy 2.4.3, pytest 8.3.5; Intel Core Ultra 9 185H (22 threads), RTX 4060 Laptop (not used for training).
