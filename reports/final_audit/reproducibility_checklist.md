# Reproducibility checklist

| Item | Status | Where |
|---|---|---|
| Pinned dependency versions | done | `requirements-lock.txt` (Python 3.12) |
| Raw dataset identification | done (SHA-256 of every raw file; TON-IoT matched to the authors' folder) | `reports/final_audit/dataset_provenance.md` |
| Cleaned dataset hashes | done | `manifests/manifest_meta.json`; `tests/test_dataset_determinism.py` |
| Cleaning pipeline | done | `data_prep/prepare_clean.py` |
| Experiment configurations and seeds | done | runner scripts; `manifests/experiment_manifest.csv` |
| Pre-declared plans, committed before runs | done (verified against git and file times) | `reports/PREDECLARED_*.md`, `reports/PLAN_2026-10-27_audit_corrections.md`, `reports/final_audit/statistical_consistency.md` |
| Privacy accounting reproducible | done (15,900 client budgets recomputed exactly) | `scripts/reconcile_accounting.py` |
| Runs reproducible | done for sampled runs (4/4 exact) and for all 240 Table 10 runs | `scripts/reproduce_check.py`, `scripts/regenerate_table10.py` |
| Statistics and decisions | done | `evaluate_*.py`, `analyze_*.py` |
| Tables and figures generated from artifacts | done; regeneration test | `paper/make_tables.py`, `paper/make_figures.py`, `tests/scientific_validation/test_table_artifacts.py` |
| Clean build | done | `paper/build.sh` |
| Automated scientific tests | done | `tests/` |
| **Public repository URL** | **missing: submission blocker** | Data Availability statement |
| Raw data redistribution | not done (licence of the releases) | download instructions + hashes only |
