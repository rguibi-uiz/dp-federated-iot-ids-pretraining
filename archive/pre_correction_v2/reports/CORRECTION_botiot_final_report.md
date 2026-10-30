# Bot-IoT label-leak correction (v1): final report, 2026-10-29

Branch `botiot-leak-correction`, worktree `/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix`.
- Correction protocol committed before any corrected run: `b3ef101` (`reports/CORRECTION_botiot_label_leak_v1.md`, unchanged since).
- Results and manuscript: the commit following this report.
- Nothing was pushed. The original repository (`improved_fed_cssl_dp`, branch `experiment-machine-disjoint`, commit `a80a8ae`) and the frozen tag `submission-candidate-2026-10-29` (→ `7bd40d5`) are unchanged.

## 1. Leakage investigation
- **Cause:** `prepare_clean.py` dropped `"subcategory"`, but all 74 Bot-IoT CSV headers spell it `subcategory ` (trailing space). The column survived the drop list and column selection, so the attack subcategory was a model input in every Bot-IoT experiment. Being part of the deduplication key, it also shaped deduplication and class balancing.
- **Proof it is target-derived:** the encoded value is 2 for every benign row and one of {0, 3, 4, 5, 6} for every attack row. Value purity is 1.000; single-feature AUC is 0.9987.
- **Other columns (corrected data, `reports/botiot_column_audit.json`):** no other feature has value purity 1.
  - `seq`: purity 0.980, single-feature AUC 0.888. It is an Argus record counter and part of the dataset authors' own feature selection. Kept as pre-declared; removing it changes centralized HGB AUC from 0.999999 to 0.99996 and logistic-regression AUC from 0.996 to 0.986.
  - `state`: AUC 0.877. All other features are ≤ 0.76.
  - The MAC/OUI/country columns are empty and were dropped.
- **Other datasets:**
  - TON-IoT and Edge-IIoTset headers have no padded target column. The corrected script reproduces their 18 data files and their cleaning reports byte-identically, so they are **not affected**.
  - The TON-IoT machine-disjoint manifest regenerated identically.
- **Fix:**
  - Headers are stripped before processing.
  - `assert_no_target_columns` rejects normalized-name matches against `TARGET_COLUMNS`.
  - Regression tests (`tests/test_target_leakage.py`, 15 tests) cover whitespace and case variants, padded-column removal, cleaned feature lists and a single-feature-AUC < 0.99 check for every dataset.
- **Rebuild:** Bot-IoT was rebuilt from the raw files. It now has 19 features (previously 20); 113 exact duplicates (previously 112); train/test 15,264 / 3,815.

## 2. Original vs corrected Bot-IoT
Full table: `reports/botiot_old_vs_corrected.md` (all 80 configurations); manuscript Appendix C (Table A3).

| Configuration | AUC old → new | F1 old → new |
|---|---|---|
| Centralized | 1.0000 → 0.9992 | 1.000 → 0.992 |
| FedAvg+DP, 20% labels | 0.9988 → 0.9878 | 0.996 → 0.950 |
| FedAvg+DP, 5% labels (40 seeds) | 0.9926 → 0.9676 | 0.887 → 0.711 |
| Contrastive warm-up 5 + DP, 5% (40 seeds) | 0.9863 → 0.9644 | 0.934 → 0.859 |
| Public + DP ε = 3, random 5% pool | 0.9989 → 0.9966 | 0.998 → 0.981 |
| Scratch ε = 3, random 5% pool | 0.9986 → 0.9901 | 0.997 → 0.955 |
| Public + DP ε = 3, pool from other machines | 0.9996 → 0.9952 | 0.997 → 0.976 |

- **AUC:** private-model AUC changes by −0.033 to +0.002.
- **Precision at a simulated 1% attack rate (Table 11):** private models 0.75–0.88 → **0.14–0.32**; non-private 0.98 → **0.50–0.57**.

## 3. Statistical conclusions: all original families recomputed with unchanged rules

| Family | Before | After | Change |
|---|---|---|---|
| Follow-up, 48 tests | no variant passes; 2 significant losses | no variant passes; **4** significant losses (Bot-IoT every-round: lf 0.05 AUC, lf 0.1 F1 and AUC; Edge-IIoTset lf 0.05 AUC) | verdict unchanged |
| **Confirmatory contrastive warm-up, 3+3, 30 seeds** | **NOT CONFIRMED** (F1 gain TON-IoT only; AUC loss Edge-IIoTset and Bot-IoT) | **CONFIRMED** (F1 gain TON-IoT +0.067 and Bot-IoT +0.163, both Holm p < 0.001; AUC loss only on Edge-IIoTset −0.022) | **verdict changed** |
| Public pilot (2) | failed | failed (Edge-IIoTset/TON-IoT only) | unaffected |
| Public vs scratch (14) | 14/14 gains | 14/14 gains; Bot-IoT Δ_init +0.0003…+0.0007 → **+0.0047…+0.0079** | verdict unchanged |
| Other machines vs public-only *and* scratch (12) | none | **Bot-IoT** beats both (+0.0071, +0.0056; Holm p < 0.001), rule needs 2 of 3 | verdict unchanged (not confirmed). Edge-IIoTset/TON-IoT statuses unchanged; their Holm p moved (0.13 → 0.075; 0.16 → 0.082) |
| Machine-disjoint (sign rule) | Bot-IoT not established | not established | unchanged |

**Interpretation of the changed verdict:**
- The warm-up's F1 gain comes from the default operating point. On Bot-IoT, recall rose 0.71 → 0.85 and FPR fell 0.19 → 0.11. AUC (0.968 vs 0.967) and PR-AUC (0.958 vs 0.955) are unchanged; on Edge-IIoTset AUC is significantly lower.
- The paper therefore reports the confirmation and explicitly states it is not evidence of better discrimination.

**Claims withdrawn or corrected:**
- "SSL never reliably improved / did not improve in any configuration" → "never significantly improved AUC in any pre-declared test; a warm-up raised F1 on two datasets".
- "AUC significantly worse on Bot-IoT" in the confirmatory test.
- "Bot-IoT saturated" (Sections 7.2, 7.3, Fig. 6).
- "On Bot-IoT, differences below 0.007".
- Bot-IoT operational precision 0.75–0.88 / 0.98.
- "Bot-IoT is not a low-precision case".
- The Bot-IoT example "public pretraining triples FPR" is replaced by a TON-IoT example: AUC up, precision not.
- "The informative-but-not-sufficient regime was not established": it now appears on Bot-IoT with a pool from other machines.

## 4. Privacy accounting (exact verification)
- `scripts/reconcile_accounting.py`:
  - 15,900 client-runs; max |stored − recomputed RDP| = 0.
  - Executed steps = rounds × int(1/q) for every client-run.
  - Calibrated runs: max(ε_RDP − target) = −3.1e-13; PRV worst-client values reproduced exactly (900 runs); max P(empty batch) = 2.7e-20.
- Machine-disjoint Bot-IoT, exact-step mode:
  - all 80 DP runs have worst-client RDP ε ≤ target and PRV ≤ RDP;
  - steps = rounds × ⌈m/64⌉ for all 800 client logs (test `test_dp_runs_exact_steps_and_budget`).
- Budgets of the self-supervised grid are unchanged in kind: σ = 1 gives weak privacy, worst case ε ≈ 26–32.
- Proposition 1 is unchanged; the correction affects only which columns are features.

## 5. Machine-disjoint evaluation
- **TON-IoT:** unchanged (manifest identical, runs untouched). No consistent difference.
- **Bot-IoT:** splits regenerated on corrected data by the same rule; 120 runs. At ε = 3:
  - Δ_init split means −0.000 / +0.016 / +0.018 / +0.096;
  - Δ_private −0.001…+0.000;
  - both NOT ESTABLISHED.
- **Bot-IoT means over splits:** public-only 0.993, scratch ε3 0.961, Public+DP ε3 0.993, non-private 0.979.
- **Limitations kept:** one attacker per test set, host versus attack-family shift, source IPv4 ≠ device.

## 6. Manuscript (`paper/main.tex`; PDFs `paper/main.pdf` with line numbers, `paper/main_reading.pdf` without)
- **Changed text:**
  - Abstract (190 words); contributions 1, 4, 5.
  - **New §4.2** "Target-Derived Columns: An Error in Our First Analysis and Its Correction".
  - §6.1, §6.2 (corrected verdict and its interpretation), Table 4 caption and verdict (‡).
  - §7.2, §7.3, Fig. 6 caption, §7.5 (Bot-IoT machine-disjoint sentence), §8.
  - §9.1 title and text, §9.2, §9.3, §9.4 item (ix), §9.5, §10.
  - **New Appendix C** with Table A3.
- **Regenerated tables:** main grid, contrastive tests, public random, public source-IP, probe, original-vs-corrected preprocessing, leakage, operational, costs (Bot-IoT row only).
- **Regenerated figures:** curves, forest, source-IP.
- Length: 22 pages; 0 overfull or undefined references.

## 7. Reproducibility
- **Commands:** REPRODUCE.md (row "Bot-IoT correction v1"); `run_correction_botiot.sh`; logs in `archive/run_correction_botiot_part{1,2,3}.log` and `archive/reanalysis.log`.
- **Runner bug found during the reruns and fixed:** `_pred` was not popped before JSON serialization in the two public runners. It affects saving only; one partial file was deleted and rerun.
- **Old results:** preserved in `archive/botiot_leaky/` (811 files), `archive/pre_correction/` (reports, tables, main.tex), the original repository and the frozen tag.
- **Verification:**
  - tests 294 passed;
  - numerical audit 28/28 VERIFIED;
  - reproduction check 6/6 exact (2 new corrected Bot-IoT cases);
  - dataset manifest rebuilt (Edge-IIoTset and TON-IoT hashes unchanged).
- **Hashes (SHA-256, first 16 hex):**
  - main.tex c205cf0a68ec5809
  - main.pdf 357fc5b2a906f917
  - main_reading.pdf d4940bc5b1c849a8
  - data_clean/botiot/X_train.npy 37c69d6e472c823a
  - correction protocol cf82f90db3c11113 (identical to the pre-run commit)
- **Public package:** the earlier clean copy (`/home/rguibi/researchs/dp-federated-iot-ids-pretraining`) is **outdated** and must be rebuilt from this branch.

## 8. Remaining scientific limitations
- Benchmarks only. The guarantee covers the cleaned benchmark; benchmark construction and host assignment are excluded.
- Thresholds are uncalibrated: the default argmax rule, with prevalence simulated by subsampling.
- The confirmed SSL effect is metric-specific (F1 at the default threshold).
- `seq` remains a possible capture-order proxy in Bot-IoT.
- Unseen-host evaluation: one attacker per split, few benign test hosts, 3–4 splits.
- Binary tasks only, 10 simulated clients, workstation costs, no empirical privacy attacks.

## 9. Strict review after the correction
- **R1 (IoT security), MINOR REVISION.**
  - The leak is disclosed prominently and corrected; operational claims are now uniformly cautious.
  - Remaining: no threshold calibration; machine-disjoint limited to TON-IoT/Bot-IoT with one attacker per split.
- **R2 (ML/statistics), MAJOR → MINOR REVISION.**
  - The re-analysis is complete, with unchanged rules, and the changed verdict is reported transparently with its operating-point interpretation.
  - Request: show PR-AUC/recall for the confirmatory test in a table, not only in text. Also, the F1-primary choice in the original plan makes "confirmed" fragile; the paper says so.
- **R3 (DP), ACCEPT.** Accounting is reconciled exactly, and Proposition 1 is unaffected.
- **Editorial verdict: MINOR SCIENTIFIC REVISION REQUIRED → after addressing R2's table request, READY AFTER ADMINISTRATIVE CORRECTIONS.** Administrative items remain: co-author approval, AI statement, public repository URL, manual reference check, and the rebuilt public package.
