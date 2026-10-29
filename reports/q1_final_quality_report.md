# Q1 final quality report (2026-10-29)

Branch `q1-final-quality-audit`, based on tag `submission-candidate-2026-10-29` (commit 3fc11c1, not modified). Nothing pushed, published or submitted.

## A. Summary verdict
Privacy: **VALIDATED UNDER EXPLICIT RESTRICTIONS** (unchanged). Numbers: **24/24 verified**. Editorial: **ready for Sensors after administrative items**; for a Q1 security journal, expect **major revision** (see F). Score 7.8/10 (`reports/q1_quality_assessment.md`).

## B. Privacy (Proposition 1)
Independently re-checked: adjacency add/remove on one client; m_k public so q_k, steps, gradient scale, σ and aggregation weights are data-independent; Poisson sampling with noised empty batches; adaptive composition over the full server transcript; parallel composition across disjoint clients gives max_k ε_k. Exclusions (benchmark construction, SSL-pool conditional DP, legacy-preprocessing runs, secure_mode off, malicious server/collusion) are stated in the paper. The 98 client-runs with ⌈m/64⌉−1 steps have budgets below target; disclosed.

## C. Numerical audit
`scripts/numerical_audit.py`: 13 tables + 11 text claims, 24/24 VERIFIED (`reports/q1_verification_logs/numerical_audit.txt`).

## D. Manuscript changes (paper/main.tex, 3 sentences)
1. §7: σ calibrated so the worst-case RDP upper bound does not exceed the target (removed "exactly").
2. §7.4: equivalence-sounding "matches" → descriptive difference, no equivalence test.
3. §2: novelty claim narrowed to the cited federated IoT-IDS studies.
No numbers, tables, figures or references changed.

## E. Δ_init vs Δ_private
Clear as written (defined in §7, reported separately in tables, abstract and conclusions). No change.

## F. Generalization limitations: decision **B**
Acceptable for a methodological/evaluation contribution with the limits stated (§9.5: public pools benchmark-derived; 80–84% of test records from private clients' machines). A Q1 reviewer will likely ask for a machine-disjoint test. Not run, because the brief requires authorization for new experiments. If authorized, the cheapest strengthening step is a **pre-declared machine-disjoint test split** reusing the existing source-IP code and data (no download), followed by **validation-set threshold calibration** (never on the test set). External datasets would require downloads and are out of scope.

## G. Literature
Novelty sentence narrowed (D.3). Bibliography: 21 DOIs verified/added/corrected via Crossref; 16 entries without a confident Crossref match remain for manual metadata check, mostly ML conference papers that have no DOI (e.g. McMahan 2017, Chen 2020, Karimireddy 2020, Mironov 2017, Holm 1979). No DOI was invented.

## H. Publication readiness
- Secrets/keys: none found.
- Personal paths: removed from code and README (`prepare_clean.py`, `split_diagnostic.py`, `build.sh`, `run_exploratory.sh`, `run_followup.sh` now use `PY`, `FEDCSSL_RAW_ROOT`, `FEDCSSL_LEGACY_ROOT`; documented in REPRODUCE.md). Historical `reports/` files still mention local paths and are left as records.
- Emails: only author affiliations in main.tex and MDPI class files.
- Large files: largest tracked file 2.8 MB (accountant CSV); no dataset files tracked. Raw datasets must be obtained from their owners (UNSW for Bot-IoT/TON_IoT; Edge-IIoTset authors).
- Do not upload `paper/preview_tex/` (local stub packages) or `paper/main_pre_audit.tex` to MDPI.

## I. Verification (logs in `reports/q1_verification_logs/`)
| Check | Command | Result |
|---|---|---|
| Tests | `python -m pytest -q tests` | 103 passed (re-run after path changes: 103 passed) |
| Numerical audit | `python scripts/numerical_audit.py` | 24/24 VERIFIED |
| Reproduction | `python scripts/reproduce_check.py` | 4/4 REPRODUCED, max diff 0 |
| Build | `PY=<venv python> bash paper/build.sh` | 19 pages, 0 overfull/undefined |

## J. Three strict reviews
**R1 (DP/ML):** Proof is sound and the scope is honest. Asks for equivalence tests if "no added value" is to be claimed; the paper now claims only descriptive differences. *Minor revision.*
**R2 (IoT security):** Strong leakage audit; findings useful for the community. Main concern: test machines overlap with training machines, and the threshold is not calibrated, so operational numbers are pessimistic or optimistic in unknown ways. *Major revision* at a Q1 security venue; *minor* at Sensors.
**R3 (Methodology/statistics):** Pre-registration via git-timestamped plans is exemplary; Holm families correct. Wants the public-machine selection to be data-independent in future work. *Minor revision.*
**Editorial decision (simulated):** Sensors: minor revision likely. Q1 (e.g. Computers & Security): major revision likely unless F's experiment is added.

## K. Freeze
- Base tag: `submission-candidate-2026-10-29` → commit 3fc11c1 (untouched).
- SHA-256 (first 16 hex): main.tex 0e400f4e295dd05b, main.pdf 3368ea9391a1e852, main_reading.pdf 4137d0b129879d06, refs.bib eb314f597ac5f855 (unchanged).
- Modified: paper/main.tex, paper/main.pdf, README.md, REPRODUCE.md, data_prep/prepare_clean.py, data_prep/split_diagnostic.py, paper/build.sh, run_exploratory.sh, run_followup.sh; added these two reports and verification logs.
- Unchanged vs tag (verified with `git diff`): PREDECLARED_* and PLAN_* plans, outputs*/, results/, data_clean/. Raw datasets outside the repo were not written.
- Remaining author actions: public repository URL; co-author approval (including the AI-use statement); manual check of the 16 references listed in G.
