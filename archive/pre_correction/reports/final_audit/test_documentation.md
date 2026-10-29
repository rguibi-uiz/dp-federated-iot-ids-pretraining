# What the tests establish (73 tests, `python -m pytest tests`)

| Test file | Establishes | Does not establish |
|---|---|---|
| tests/scientific_validation/test_privacy_mechanism.py | neighbours (one record added/removed) run identical q, steps, scaling, σ and accounted ε; empty batches still add noise; aggregation and calibration use declared sizes | that the Poisson-subsampled Gaussian mechanism is DP (cited analysis) |
| tests/test_dp_accounting.py | DP configuration passed to Opacus; Poisson rate from public size; executed steps = accounted steps; accountant persistence; calibration ≤ target; stored budgets recompute | correctness of Opacus' RDP/PRV numerics |
| tests/test_preprocessing_privacy.py, tests/test_privacy_boundary.py | public features, test features and public pretraining do not change when private rows change; release is the final round | privacy of benchmark construction |
| tests/test_no_train_test_overlap.py | no exact test record in training (final and raw features) | absence of near-duplicates |
| tests/test_machine_disjointness.py | public and private source machines are disjoint; fast pool search equals the original | disjointness of test machines (they overlap; see machine_overlap.csv) |
| tests/test_dataset_determinism.py | dataset hashes and partitions are deterministic | provenance of the raw releases |
| tests/test_statistical_consistency.py, tests/scientific_validation/test_table_artifacts.py | Holm implementation, family sizes, seed pairing, decisions recomputed from runs, tables regenerate exactly | that the pre-declared rules were sensible |
| tests/scientific_validation/test_operational_metrics.py | Table 10 formulas, prevalence construction, achievable ROC points, aggregation reconciliation | suitability of the fixed threshold |
| tests/test_manuscript.py | every float referenced, no undefined references, only the repository-URL placeholder remains | correctness of prose |
