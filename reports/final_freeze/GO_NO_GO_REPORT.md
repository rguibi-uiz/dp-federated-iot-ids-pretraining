# GO / NO-GO submission report: Paper B (2026-10-31)

- **Branch:** `paper-b-go-nogo`, commit `e481d58`, in `/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix`.
- **Base:** tag `paper-b-final-candidate-2026-10-31` (unchanged). No experiments were run. Paper A was not touched. Nothing was pushed or submitted.

## Verdict: **NO-GO until two administrative items are done; scientifically GO**

| # | Check | Evidence | Result |
|---|---|---|---|
| 1 | Proposition 1 vs code | see the code-evidence list below this table | **PASS** |
| 2 | Preprocessing isolation | SSL: `data.py` l.57–60 fits `fit_public_preprocessing` on ∪U_j only. Public: `public.py` l.85–93 fits on C only. Tests: `tests/test_ssl_preprocessing_privacy.py` (A–D), `tests/test_preprocessing_privacy.py`; 1,050/1,050 re-runs verified, 12 exact re-executions (`reports/final_freeze/ssl_rerun_manifest_audit.md`) | **PASS** |
| 3 | Privacy overstatements | full-text scan: no "end-to-end"/raw-record DP claims; every guarantee is scoped to "the cleaned benchmark" (`main.tex` §3 excl. (i)–(iv), Limitations). **Fixed this round** (`e481d58`): Figure 1 box B ("private-client records … (not the public pool)"), box A ("unlabeled pools"), the Figure 1 caption, the §7 opening and the Conclusions now say the public pool (and raw traffic) is not protected | **PASS** (after edit) |
| 4 | Table 6 interpretation | §6.2: "the experiments do not show that the warm-up ranks attacks … better …; its demonstrated benefit is a better, and more reliable, fixed-threshold operating point". The abstract says "without a demonstrated AUC gain". The safeguard is described as "not evidence of non-inferiority". No representation-quality claim (the probe is a separate, exploratory diagnostic) | **PASS** |
| 5 | Bot-IoT `seq` | §4.2: "Argus sequence number" (dataset paper), not label-derived, within-host AUC 0.87–0.88, centralized Δ < 0.0001, exploratory federated ablation −0.020 AUC, kept as pre-declared, absolute results "optimistic". Matches `reports/final_privacy_audit/botiot_seq_audit.md` and `results/botiot_seq_ablation/`. The feature and the registered runs are unchanged | **PASS** |
| 6 | Numerical consistency | `python scripts/numerical_audit.py`: 29/29 VERIFIED. `python -m pytest -q tests`: 309 passed (claim tests tie abstract, §4.2, §4.3, §6, §7.5 and §8 numbers to artifacts). Tables are regenerated from artifacts | **PASS** |
| 7 | References, provenance, availability, declarations | 48 cited works, no undefined citations. 16 entries without a Crossref match await manual metadata check (`reports/final_audit/bibliography_audit.csv`). Dataset provenance: §4 plus `reports/dataset_provenance.md` (files, row counts, TON-IoT hash). Declarations present (`main.tex` l.434–446): author contributions, funding, IRB, consent, AI-use statement, conflicts. Supplementary materials: none (optional). **Data Availability contains a placeholder** (l.442) | **PARTIAL** |
| 8 | Placeholders, acceptance, DOI | PDF text scan: the only placeholder is "[repository URL to be added before submission]" (`main.pdf`, Data Availability). Dates are blank, as is standard for MDPI submissions; "Accepted:" is the template's empty label. The footer DOI `10.3390/s1010000` is the class default (`\doinum` not set), not an assigned DOI. No acceptance claim anywhere | **FAIL until the URL is inserted** |

**Code evidence for row 1:**
- Public declared size m_k = labeled-pool size from the protocol (`fedcssl/data.py:62`, `fedcssl/public.py:100`).
- q_k = 1/⌈m_k/64⌉ and steps derive from m_k (`fedcssl/train.py:131–143`). σ is calibrated from m_k and the schedule (`train.py:213`).
- The schedule is drawn before training, from Python's RNG only (`train.py:238`).
- Persistent per-client RDP and PRV accountants (`train.py:245`). Noise on empty batches (`train.py:180`). Aggregation weights m_k (`train.py:264`).
- Transcript: only state dicts and public weights reach aggregation (`tests/test_privacy_boundary_regression.py`).
- Data-dependent pool construction (Dirichlet partition by label; source-IP pool from class counts) is exclusion (i).
- Accounting: `scripts/reconcile_accounting.py` is exact over 15,900 client-runs.

## Required before GO (author actions)
1. Create a **new** public repository from `/home/rguibi/researchs/dp-federated-iot-ids-pretraining-release` (single commit, synced to `e481d58`). Replace `[repository URL to be added before submission]` in `paper/main.tex` (Data Availability, l.442), then rebuild with `PY=<venv python> bash paper/build.sh`.
2. Co-author approval of the manuscript, including the AI-use statement.

Recommended before submission:
3. Manually check the 16 unmatched references.
4. Complete and send the related-manuscript disclosure (`reports/final_freeze/related_manuscript_disclosure.md`; fill in Paper A's status).

## Final files
- `/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix/paper/main.pdf` (submission; 23 pages; SHA-256 deabc2b15fd89a7b…)
- `/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix/paper/main_reading.pdf` (4faad2ba9af058f2…)
- `paper/main.tex` (f6dc828da607a565…)
