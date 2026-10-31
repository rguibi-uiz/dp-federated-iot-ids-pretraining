# FINAL SUBMISSION FREEZE REPORT: Paper B (2026-10-31)

- **Repository and branch:** worktree `/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix`, branch `paper-b-final-submission-freeze`.
- **Base:** tag `paper-b-candidate-2026-10-31` (`36652fb`), unchanged. Earlier tag `submission-candidate-2026-10-29` (`7bd40d5`), unchanged.
- **Nothing was pushed, published or submitted.**

## Issue register
| # | Issue | Class | Resolution |
|---|---|---|---|
| 1 | Abstract "every private model at most 0.32" holds only for Table 11's settings (20% pools reach 0.45) | WORDING CORRECTION | scoped (C) |
| 2 | Categorical contrastive phrases ("did not rank better", "similar ROC curve", "did not improve discrimination") | WORDING CORRECTION | evidence-matched (D) |
| 3 | Provenance of the 1,050 v2 re-runs not independently audited | NUMERICAL VERIFICATION | manifest audit PASS (E) |
| 4 | Table generator could fall back to pre-v2 PR-AUC artifacts | NUMERICAL VERIFICATION | fallback removed (not triggered; tables unchanged) |
| 5 | `manifests/experiment_manifest.csv` predated the v2 re-runs | NUMERICAL VERIFICATION | rebuilt (1,050 entries updated) |
| 6 | Reading copy showed line numbers in the abstract area | WORDING CORRECTION (presentation) | `build.sh` fixed |
| 7 | Public package history contains superseded probe outputs and reports | ADMINISTRATIVE REQUIREMENT | clean single-commit release candidate prepared (J) |
| 8 | Bot-IoT `seq` shortcut risk | DOCUMENTED LIMITATION | verified as reported (G) |
| 9 | Threshold not calibrated; simulated prevalence; binary task | DOCUMENTED LIMITATION | unchanged |
| 10 | Repository URL, co-author approval, AI statement, 16 references, editor disclosure | ADMINISTRATIVE REQUIREMENT | open (L) |

## A. Executive verdict
- Paper B is **scientifically ready**.
- This round found no new validity problem, only scope and wording issues and provenance gaps, all fixed and verified.
- Administrative actions remain.

## B. Changes made
| File | Why |
|---|---|
| `paper/main.tex` | (1) operational scope in the abstract (197 words), contribution 5, §4.2, §8 and the Conclusions; (2) contrastive wording in the abstract, contribution 4, §6.2, §9.1 and the Conclusions |
| `paper/make_tables.py` | removed the pre-v2 PR-AUC fallback; tables regenerated identical |
| `paper/build.sh` | reading copy without line numbers |
| `scripts/operational_scope.py` (new) | exact per-seed precision at 1% for every public-data setting |
| `scripts/ssl_rerun_manifest.py` (new) | provenance audit and exact re-execution of a sample |
| `scripts/numerical_audit.py`, `tests/scientific_validation/test_operational_claims.py` | claims re-scoped and tied to artifacts |
| `manifests/experiment_manifest.csv`, `manifest_meta.json` | rebuilt after the v2 re-runs |
| `reports/final_freeze/*` | this round's reports |
| `paper/main.pdf`, `paper/main_reading.pdf` | rebuilt |

**No experiment, result artifact, plan or decision rule was changed.**

## C. Operational-precision clarification
- **Original claim:** "mean precision of every private model was at most 0.32".
- **Evidence:** `reports/final_freeze/operational_scope.json`, exact from the stored per-seed TPR/FPR. Max mean precision at 1% for private models:

| Scope | Edge-IIoTset | TON-IoT | Bot-IoT |
|---|---|---|---|
| Table 11 (random 5% and other machines, ε = 3) | 0.084 | 0.177 | 0.325 |
| All public-data settings (also 20% pools, ε = 8) | 0.158 | 0.177 | 0.454 |

- **Cause:** main-table selection (cause D), plus the definitional difference between Table 11's Monte-Carlo estimate (0.321) and the analytic per-seed value (0.325). No numerical error.
- **Corrected abstract:** "mean alert precision of private models stayed below 0.2 on Edge-IIoTset and TON-IoT and below 0.5 on Bot-IoT in all public-data settings".
- **§8:** keeps Table 11's ranges (0.14–0.32 private, 0.50–0.57 non-private) and adds the all-settings bound with the 0.45 maximum (Bot-IoT, public pretraining, 20% pool). The stronger configuration is reported, not omitted.
- **Contribution 5, §4.2 and the Conclusions:** scoped the same way. "Every private model" no longer appears.

## D. Confirmatory contrastive result (`contrastive_interpretation.md`)
- **CONFIRMED under the unchanged plan:**
  - ΔF1 TON-IoT +0.070 and Bot-IoT +0.162 (Holm p < 0.001); Edge-IIoTset +0.012 (0.453);
  - ΔAUC +0.008 (0.104), −0.002 (0.586), −0.023 (0.001).
- **Interpretation, as stated in the paper:**
  - Fixed-threshold F1 improved on two datasets; recall rose and FPR fell (descriptive).
  - No demonstrated improvement in ROC-AUC or PR-AUC, and no claim that the rankings are identical.
  - Calibration was not measured. The safeguard is a failure to detect a significant AUC loss, not non-inferiority.
  - The threshold-calibration limitation is kept.

## E. Self-supervised re-run manifest (`ssl_rerun_manifest_audit.md`, `.json`, `.csv`)
| Category | Count |
|---|---|
| Expected | 1,050 |
| Present | 1,050 |
| Verified | 1,050 |
| Missing | 0 |
| Duplicate | 0 |
| Stale | 0 |
| Inconsistent | 0 |

- **Per run:** present in the logs, written after the protocol commit, byte-different from the archived version, metadata matching the path, integer step derivation, RDP ε recomputed, PRV ≤ RDP.
- **Exact re-execution:** 12 stratified runs reproduce exactly under the corrected preprocessing, and none reproduces under the old one.
- **Mixed generations:** none, except the explicit correction tables A2 and A3.

## F. Differential privacy (`seq_and_privacy_boundary_notes.md`; unchanged since the last audit)
- **Setup B:** (ε_k, δ = 10⁻⁵)-DP of the server transcript for private client records of the cleaned benchmark (add/remove adjacency, public m_k), ε ∈ {3, 8} calibrated; worst-client RDP ≤ target in every run.
- **Setup A:** the same guarantee for labeled pools only, conditional on all unlabeled pools and the transform fitted on them. Unlabeled pools are unprotected. Weak ε (≈ 15–36 per run).
- **Exclusions:** raw-data construction; legacy runs and the pilot; secure_mode off (no implementation hardening); malicious server and collusion.
- **Accounting reconciliation (executed):** 15,900 client-runs, max |Δ| = 0; calibrated runs ≤ target.

## G. Bot-IoT `seq`
- **Evidence:** "Argus sequence number" (dataset paper, verified); not target-derived; within-host single-feature AUC 0.87–0.88; centralized ablation Δ < 0.0001; exploratory federated ablation −0.020 AUC.
- **Paper:** keeps the feature (pre-declared in v1) and reads absolute Bot-IoT results as optimistic.
- **Remaining uncertainty:** how much of the private Bot-IoT performance is shortcut learning. Not quantified beyond the one ablation.

## H. Related-manuscript disclosure
Editor-facing draft: `related_manuscript_disclosure.md`, with a [STATUS OF PAPER A] field for the authors to fill. The overlap findings were re-checked against `paper_a_b_overlap.md` and Paper B's code: no reused runs, tables, figures, proofs or text; one shared data artifact (the 55.9% duplication measurement), which the paper states.

Paper A integrity: this session made no writes to Paper A's directories. Paper A's repository shows separate activity today (latest commit `e903ee4`, 10:12 UTC, clean tree).

## I. Numerical consistency
- Numerical audit: 29/29 VERIFIED.
- Claim tests (operational scope, confirmatory, Bot-IoT correction, machine-disjoint, Section 7.5): pass.
- Tables regenerated from artifacts: no changes this round.
- **Discrepancies:** only issue 1, a scope problem (fixed).

## J. Reproducibility (executed 2026-10-31; log `reports/final_freeze/validation_log.txt`)
| Check | Result |
|---|---|
| `python -m pytest -q tests` (working copy) | 309 passed |
| same, clean release candidate (data symlinked temporarily) | 309 passed |
| `python scripts/numerical_audit.py` | 29/29 VERIFIED |
| `python scripts/ssl_rerun_manifest.py --reexec 12` | 1,050/1,050 verified; 12/12 exact |
| `python scripts/reconcile_accounting.py` | exact |
| `python scripts/reproduce_check.py` | 6/6 exact |
| `python scripts/build_manifest.py` | 2,310 runs, dataset hashes unchanged |

**Not claimed:** a full reproduction of all experiments. Only the sampled re-executions above were run.

**Packages:**
- `/home/rguibi/researchs/dp-federated-iot-ids-pretraining`: history-preserving; synced; its history contains superseded results.
- `/home/rguibi/researchs/dp-federated-iot-ids-pretraining-release`: **recommended for publication**. A single commit with the same tree plus `PROVENANCE.md` (the commit hashes and times of all plans and correction protocols in the private repository). No archive, no leaky or pre-v2 results, no Paper A material, no datasets, no personal paths or credentials.

## K. Final PDFs
`/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix/paper/`:
- `main.pdf` (submission, with line numbers);
- `main_reading.pdf` (no line numbers).

Both are 23 pages, with 0 errors, overfull boxes or undefined references, and were visually checked on the pages changed this round.

## L. Remaining blockers
- **Scientific:** none.
- **Administrative:**
  1. Co-author approval, including the AI-use statement.
  2. Manual check of 16 references.
  3. Create a **new** public GitHub repository from the release candidate, then add its URL to the Data Availability statement:
     ```
     cd /home/rguibi/researchs/dp-federated-iot-ids-pretraining-release
     git remote add origin <new-empty-repo-url>
     git push -u origin main
     ```
     Do not reuse the existing private repository, whose history contains pre-correction results.
  4. Complete and send the related-manuscript disclosure after confirming Paper A's status.

## M. Reviewer assessments
**Reviewer 1 (differential privacy): MINOR REVISION.**
- *Verified:* the conditional guarantee, the preprocessing boundary (tests A–E), the accounting reconciliation and the re-run provenance.
- *Minor:* weak ε in Setup A (stated); secure_mode off (stated).
- *Remaining:* unlabeled pools unprotected; benchmark construction excluded.

**Reviewer 2 (ML and statistics): MINOR REVISION.**
- *Verified:* the confirmatory result and its interpretation; families recomputed; 1,050/1,050 provenance; operational claims scoped.
- *Minor:* F1-primary design; no calibrated baseline; three to four splits for unseen hosts.
- *Remaining:* benchmark data only.

**Reviewer 3 (IoT security): MINOR REVISION.**
- *Verified:* Bot-IoT leak correction; `seq` disclosure; precision bounds with honest maxima.
- *Remaining:* simulated prevalence; possible `seq` shortcut; IPv4 hosts are not devices; no deployment data.

## N. Editorial recommendation: **READY AFTER ADMINISTRATIVE CORRECTIONS**
All scientific gates pass or are disclosed limitations. Every number traced in this round matches its artifact. The remaining items are author actions.

| Quality gate | Evidence | Status |
|---|---|---|
| Self-supervised preprocessing isolation | code + tests A–E (executed) | PASS |
| Conditional DP guarantee | formal statement + implementation audit | PASS |
| Public-pretraining privacy | data-flow check, accounting reconciliation | PASS |
| Corrected SSL run provenance | manifest audit + 12 exact re-executions | PASS |
| Bot-IoT label leakage | guard and leakage tests | PASS |
| Bot-IoT `seq` limitation | two ablations, disclosure | PARTIAL (disclosed limitation) |
| Confirmatory F1 interpretation | plan, decision file, confusion matrices | PASS |
| Public-only comparisons | decision files (byte-identical) | PASS |
| Machine-disjoint evaluation | group manifests, tests | PASS |
| Operational precision | exact per-seed recomputation, Table 11 tests | PASS |
| Numerical consistency | 29/29 audit, claim tests | PASS |
| Paper A/B separation | overlap audit, disclosure draft | PARTIAL (disclosure to be completed by authors) |
| Reproducibility | executed checks (J) | PASS |
| LaTeX build | fresh compilation | PASS |
| Administrative completeness | author review | FAIL (open actions L1–L4) |
