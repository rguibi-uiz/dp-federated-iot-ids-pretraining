# FINAL PAPER B REPORT: final privacy audit and correction v2 (2026-10-30/31)

- **Repository and branch:** worktree `/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix`, branch `paper-b-final-privacy-audit`.
- **Commits:** protocol `0c02cee`, written before any rerun; results and manuscript `59b3098`; this report in the following commit.
- **Untouched:** earlier tag `submission-candidate-2026-10-29` (→ `7bd40d5`) and the original repository. Nothing was pushed, published or submitted.

## A. Executive summary
- The final audit found one more genuine privacy-validity problem. In the self-supervised experiments, preprocessing was fitted on all training rows, labeled (DP-protected) records included, so the paper's conditional guarantee did not hold as stated.
- Fix: fit the preprocessing on the unlabeled pools only, which the guarantee already conditions on. The guarantee is now true as stated.
- All 1,050 affected runs were re-executed under a protocol frozen before the reruns. No pre-declared verdict changed, and the numbers moved little.
- Two further text inaccuracies were found and fixed:
  - the low-label ε range ("≈26–32"; actually 20–36 per run);
  - the understated role of Bot-IoT `seq` for private models.
- Paper B is **scientifically ready**; administrative items remain (L).

## B. Preprocessing privacy audit
Full table: `preprocessing_dataflow.md`.
- **Before:**
  - `prepare_clean.py` l.222 `select_columns_train_only(train)` and l.225 `fit_transform_train_only(train, test)` fit the column filter, medians and StandardScaler on all 38,320 / 38,262 / 15,264 training rows.
  - `fedcssl/data.py` `build_clients` loaded these features (l.10–12) and only then split them into clients and labeled/unlabeled pools.
- **After:** `build_clients(preprocess="unlabeled")` (l.40–64) fits `fit_public_preprocessing` (`public.py` l.40) on ∪U_j, which is 30,656–36,403 rows depending on the label fraction.
- **Other dependencies:**
  - Encoding, deduplication, balancing, the train/test split and the partition are benchmark construction (exclusion i).
  - Re-dedup removed 0 training rows.
  - Test-collision removal affects evaluation only.
  - No batch norm, no validation-based selection, a fixed argmax threshold.
  - The public pilot used the legacy features (exclusion iii, now explicit).

## C. Conditional-DP verdict (`conditional_dp_verdict.md`)
| Pipeline | Verdict |
|---|---|
| Setup B (public pretraining) | **VALIDATED** (restrictions i, iii, iv) |
| Setup A as implemented up to `874ca7e` | **INVALID as stated** |
| Setup A after correction v2 | **CORRECTED AND VALIDATED**: (ε_k, δ)-DP of the server transcript for labeled pools L_k under add/remove adjacency, conditional on all unlabeled pools, the transform fitted on them, other clients' labeled pools, the declared m_j, the schedule and the seeds; δ = 1e-5; ε_k from the RDP conversion of s_k subsampled Gaussian steps; unlabeled pools unprotected; exclusions i–iv |
| Machine-disjoint | **VALIDATED** |

## D. Corrections
**Code:**
- `fedcssl/data.py`: `split_indices`; `build_clients(preprocess=...)`, default `"unlabeled"`; `"trainsplit"` reproduces archived runs.
- `scripts/confirmatory_prauc.py` now points to the archived runs.

**Tests (new, 14):**
- `tests/test_ssl_preprocessing_privacy.py`: tests A–D, mode parity, and documentation of the old dependence.
- `tests/test_privacy_boundary_regression.py` (test E): data-access boundary, step and ε accounting, server sees only states and public weights.
- `tests/test_botiot_correction_claims.py` updated.

**Experiments:**
- Archived: 990 grid runs and 60 probe runs → `archive/ssl_trainsplit_preproc/`.
- Re-executed: all 1,050.
- Exploratory `seq` ablation: 20 runs.

**Manuscript:**
- §3: public list and exclusions (ii), (iii).
- §4.1 fitting population; new §4.3 (second correction).
- §4.2 `seq` disclosure, with the AUC change range −0.035…+0.002.
- Figure 1 node and caption.
- §5.3: Fed-CSSL provenance.
- Contribution 1 and the Table 1 caption: provenance of the original preprocessing.
- §6.1 and §6.2 numbers; the plan-deviation note; safeguard wording ("no *significant* AUC loss … not evidence of non-inferiority").
- Table 4 rule wording; Table 6 caption.
- §6.2 ε range: 20–36.
- §6.3 probe numbers.
- 23 pages.

## E. Rerun status
| Experiment | Runs | Rerun? | Why |
|---|---|---|---|
| Self-supervised grid, all label fractions and warm-ups, confirmatory, masked reconstruction (3 datasets) | 990 | yes | features depended on L_k |
| Linear probe | 60 | yes | same features (consistency) |
| Public-data (random, source-IP, both preprocessings), pilot, α sensitivity, Table 11 inputs | — | no | transform fitted on C, or already excluded; decision files byte-identical |
| Machine-disjoint | — | no | transform fitted on the public partition |

The features were identical in shape (29/35/19 columns). Configuration-mean AUC changed by −0.007…+0.006 (median |Δ| 0.0002).

## F. Confirmatory result (`contrastive_confirmation_check.md`)
- **Still CONFIRMED** under the unchanged rule:
  - ΔF1 TON-IoT +0.070, Bot-IoT +0.162 (Holm p < 0.001), Edge-IIoTset +0.012 (n.s.);
  - ΔAUC +0.008 (Holm p 0.104), −0.002 (0.586), −0.023 (0.001).
- **Descriptive diagnostics:**
  - recall 0.73→0.80 (TON-IoT) and 0.71→0.84 (Bot-IoT);
  - FPR 0.18→0.13 and 0.19→0.11;
  - PR-AUC −0.013, −0.004 and −0.022.
- **Checks:** recall and FPR are consistent with the confusion matrices in all 180 runs. Same argmax threshold for both methods, never tuned on test data.
- **Interpretation:** a better and more stable default operating point (6/30 vs 0/30 collapsed Bot-IoT seeds; 25/30 and 19/30 seeds with higher F1), not better ranking. A calibrated-threshold baseline might reduce the gap; this is stated and was not tested.

## G. Bot-IoT `seq` (`botiot_seq_audit.md`)
- Verified against the dataset paper: "Argus sequence number"; in the authors' final 10-best features.
- Not record order, not target-derived. It is much higher during attacks and separates attack from benign within attacker hosts (AUC 0.87–0.88).
- Centralized ablation: Δ < 0.0001. Federated DP ablation (exploratory): **−0.020 AUC**.
- **Decision:** kept, as pre-declared in correction protocol v1. Disclosed in §4.2, with absolute Bot-IoT results to be read as optimistic.

## H. Paper A/B overlap (`paper_a_b_overlap.md`, read-only audit)
- **Low duplicate-publication risk:** no reused text (≤ 0.6%, boilerplate only), runs, figures, tables or proofs.
- **Shared:** authors, datasets, the MLP, the DP-SGD settings, and the Fed-CSSL method that Paper B re-evaluates. B now states that this method and the "original preprocessing" come from an earlier, unpublished version of the study.
- **Contradiction:** Paper A's result files claim gains that B does not find, in particular TON-IoT at 10% labels (A: ΔAUC +0.042; B: no significant AUC gain). The design differences that may explain it are listed in the report.
- **Paper A status:** rejected at IEEE Access; Future Internet revision in progress, with a source that currently does not compile; any other submission unknown.
- **Disclosure text:** in §5.1 of the overlap report.
- **Paper A integrity:** this session wrote nothing under Paper A's directories. Its repository shows separate activity (commit `8ede59a`, 2026-10-31 09:37, clean tree) from another revision effort.

## I. Numerical consistency
- Regenerated: Tables 3 (main grid), 6 (confirm), A1 (contrastive tests), the probe and A3 (Bot-IoT fix); Figures 2 (curves) and 3 (forest).
- Unchanged in content: every other table and figure.
- Numerical audit: 29/29 VERIFIED.
- Manuscript-claim tests: all pass. They caught three rounding slips of mine, all corrected: TON-IoT ΔF1 +0.070, TON-IoT recall 0.80, Bot-IoT recall 0.84.

## J. Reproducibility (executed in this session)
| Check | Command | Result |
|---|---|---|
| Full test suite (working copy) | `python -m pytest -q tests` | 309 passed |
| Same, public package | (data symlinked temporarily) | 309 passed |
| Numerical audit | `python scripts/numerical_audit.py` | 29/29 VERIFIED |
| Reproduction | `python scripts/reproduce_check.py` | 6/6 exact (incl. 3 corrected self-supervised runs) |
| Accounting | `python scripts/reconcile_accounting.py` | exact (max diff 0) |
| Build | `paper/build.sh` | both PDFs, 23 pages, 0 overfull/undefined |

Public package `/home/rguibi/researchs/dp-federated-iot-ids-pretraining`, commit `2d4d25d`:
- source identical to the working copy;
- no archive, no leaky Bot-IoT runs, no Paper A material, no datasets.

## K. Manuscript
- Source: `paper/main.tex` (SHA-256 2dfd5091351289e8…).
- `paper/main.pdf` (submission, a1ef68f95084f888…).
- `paper/main_reading.pdf` (c1aefdb7d503fb36…).

## L. Remaining blockers
- **Scientific:** none critical. Disclosed limitations:
  - uncalibrated threshold;
  - `seq` as a possible shortcut;
  - one attacker per unseen-host split;
  - binary task only;
  - weak ε in the self-supervised grid;
  - no empirical privacy attack.
- **Administrative:**
  1. co-author approval, including the AI-use statement;
  2. manual check of 16 references;
  3. a new public repository and its URL in the Data Availability statement; do not push to the existing private repository, which holds pre-correction history;
  4. the editor disclosure of the related manuscript, after confirming Paper A's actual status.

## M. Reviewer reports
**Reviewer A (differential privacy): MINOR REVISION.**
- *Corrected:* the Setup A preprocessing dependence. The guarantee is now precise, and the exclusions are explicit.
- *Minor:* the self-supervised ε (20–36) is weak, which the paper states, and secure RNG is off.
- *Remaining:* benchmark construction, unprotected unlabeled pools, the honest-but-curious server.

**Reviewer B (ML and statistics): MINOR REVISION.**
- *Corrected:* families recomputed; plan deviation disclosed; safeguard wording; ε range.
- *Major:* none.
- *Minor:* the F1-primary rule makes "confirmed" an operating-point claim, which the paper explains. Calibrated baselines are not tested.
- *Remaining:* simulated prevalence, benchmark data only.

**Reviewer C (IoT security): MINOR REVISION.**
- *Corrected:* Bot-IoT leak; `seq` disclosure with the federated ablation; unseen-host evaluation with the IPv4 ≠ device caveat.
- *Minor:* every private model has low precision at 1% prevalence, which the paper states.
- *Remaining:* no real deployment data; `seq` kept.

## N. Final editorial decision: **READY AFTER ADMINISTRATIVE CORRECTIONS**
- All scientific quality gates pass or are disclosed restrictions (gate table below).
- The only critical issue found (the Setup A privacy dependence) was corrected and every affected experiment re-executed, with unchanged verdicts.
- What remains is the author and administrative actions in L.

| Gate | Evidence | Status |
|---|---|---|
| SSL preprocessing privacy | code trace, tests A–E | PASS (after correction v2) |
| Conditional DP guarantee | formal statement + implementation audit | PASS |
| Public-pretraining DP guarantee | data-flow, accountant reconciliation | PASS |
| Bot-IoT leakage correction | rebuilt pipeline, guard tests | PASS |
| Bot-IoT `seq` | feature audit, two ablations | PARTIAL (retained, disclosed limitation) |
| Confirmatory F1 conclusion | plan, decision file, confusion matrices | PASS |
| Statistical consistency | families recomputed, audit | PASS |
| Paper A/B overlap | contribution comparison | PARTIAL (editor disclosure pending) |
| Machine-disjoint results | manifests, tests | PASS |
| Operational metrics | Table 11 tests | PASS |
| Reproducibility | executed commands (J) | PASS |
| Manuscript consistency | 29/29 audit, claim tests | PASS |
| LaTeX build | fresh compilation | PASS |
| Submission administration | URL, author approval | FAIL (author actions pending) |
