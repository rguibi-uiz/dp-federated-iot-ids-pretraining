# Results reproduction

Independent re-execution (current code, original seeds and settings), tolerance 1e-6 on F1, AUC, FPR, ε, σ:

| Stored run | Max abs. difference | Status |
|---|---|---|
| outputs/edgeiiot/lf0.2/fed_cssl_dp_s1/seed_0 | 0 | REPRODUCED |
| outputs/toniot/lf0.05/fed_cssl_dp_w5_s1/seed_100 | 0 | REPRODUCED |
| outputs_public_confirm/toniot_rand0.05/scratch_eps3/seed_200 | 0 | REPRODUCED |
| outputs_public_srcip/edgeiiot/pub_sup_eps3/seed_300 | 0 | REPRODUCED |

All 2,310 stored runs were re-aggregated from their JSON files by the table and decision scripts; the decision
reports regenerate byte-identically from the stored runs (checked for the two public tests). Stored privacy budgets
were recomputed from (σ, q, steps) with a fresh accountant (`tests/test_dp_accounting.py::test_stored_budgets_recompute`).
Full re-execution of all 2,310 runs was not done (about 10 h of compute); the original public-data runs were
superseded by the corrected re-execution instead.
