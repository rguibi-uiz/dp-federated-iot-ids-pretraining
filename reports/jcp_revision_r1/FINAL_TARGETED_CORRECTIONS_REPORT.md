# Final targeted corrections report: JCP revision, round 1 (2026-12-10)

Scope: reporting and documentation corrections authorized after the independent read-only audit. No training was run,
and no code path for training, DP-SGD, preprocessing, splits, hyperparameters or decision rules was changed. No commit,
tag, push or submission was made. Paper A was not touched.

Starting state: repository `improved_fed_cssl_dp-botiot-fix`, branch `jcp-revision-r1`, HEAD `3fc741d`; release folder
`dp-federated-iot-ids-pretraining-release` HEAD `0a4bfe4`. The 10 December candidate files were preserved unchanged in
`/home/rguibi/researchs/jcp_revision/upload_round1_dec10_candidate/` (SHA-256 of the previous highlighted PDF:
567aec7b…0f693).

## A. Executive verdict
The revised manuscript is ready for JCP resubmission after the author's review of the response letter and the
author's decision to commit these changes. All corrections are reporting or documentation corrections supported by
existing artifacts; none required a new experiment.

## B. Changes made
Research repository (uncommitted):
- `paper/main.tex`: corrections listed in C–F and J below; new Appendix D (Table A5); new column in Table 10.
- `paper/refs.bib`: new entry `enisa2024threat` (verified from the report: ISBN 978-92-9204-675-0, DOI 10.2824/0710888).
- `paper/make_tables_r1.py`: Table 10 descriptive column; generator for Table A5.
- `paper/tables/tab_warmup_cal.tex` (regenerated), `paper/tables/tab_unseencal.tex` (new).
- `paper/response_r1.tex`: responses updated (see I).
- `REPRODUCE.md`: Section 6 (revision commands and analyses), corrected section/table numbers, limitations, revision
  sampling-step count.
- New analysis scripts (read stored results only): `scripts/revision_r1/unseen_calibrated.py`, `rule_p_fpr.py`,
  `netflow_feature_scan.py`, `summarize_client_level.py` (regenerates the existing `client_level.json` byte-identically).
- New reports: `reports/revision_r1/unseen_calibrated.json`, `rule_p_fpr.json`, `netflow_feature_scan.json`,
  `NETFLOW_PROVENANCE.md`; this report.
- `tests/test_revision_r1_claims.py`: test `test_targeted_correction_claims` for every new number.
Release folder (uncommitted): the same files, plus `PROVENANCE.md` (revision plan and calibration split added).
Upload folder `/home/rguibi/researchs/jcp_revision/upload_round1/`: all five files rebuilt.

## C. Warm-up explanation (Section 6.3)
- Old: "at the default threshold, the warm-up moves scores toward the attack class, which raises recall on these balanced
  test sets, but a detector whose threshold is calibrated gains nothing from it."
- New: "At that threshold, the warm-up is associated with higher recall and a lower FPR on TON-IoT (0.729 to 0.805 and
  0.181 to 0.132) and Bot-IoT (0.710 to 0.845 and 0.186 to 0.109), and the stored scores of the warm-up models are lower
  for benign flows and higher for attacks; these observations do not establish a representation-level mechanism. Once
  the threshold is calibrated independently, the fixed-threshold F1 advantage disappears or reverses."
- Evidence: per-run JSON (`outputs/<ds>/lf0.05/{fedavg_dp_s1,fed_cssl_dp_w5_s1}/seed_100..129.json`) and per-record
  scores (`results/revision_r1/reexec_table7/`): median benign score 0.317 → 0.119 (TON-IoT), 0.362 → 0.237 (Bot-IoT);
  median attack score 0.836 → 0.935, 0.588 → 0.709.
- Abstract, Discussion, Conclusions and contributions describe only the fixed-threshold gain and its disappearance; no
  mechanism claim remains. The response letter (Comment 1.3) was aligned.

## D. Unseen-host calibration (new Appendix D, Table A5; Section 8)
Source: stored scores `results/machine_disjoint/runs/<ds>/split<k>/<method>/seed_500..504.npz`; split
`reports/revision_r1/threshold_split.npz` (`md_*` keys); script `scripts/revision_r1/unseen_calibrated.py`.
- Calibration and evaluation halves are halves of each outer split's test set, i.e. both contain only held-out-host
  traffic (scenario A): the threshold is fitted on labeled traffic of the held-out population; not zero-shot. Stated in
  the manuscript.
- TON-IoT, private models (DP scratch, Public + DP): recall 0.000–0.014, precision at a 1% attack rate 0.000–0.022; runs
  without any alert: up to 4 of 5 per model and split.
- Bot-IoT, private models: recall 0.37–0.98, except Public + DP (and Public only) with 192.168.100.148 held out: no alert
  in 5/5 runs, because 1.3% of benign calibration flows have the maximum score 1.0, shared by about 600 attacks.
- Precision with no alert is undefined and reported as 0; such runs are counted (Table A5, last column).
- All splits, models and seeds are reported. The abstract range 0.19–0.64 is now scoped to random test splits, and the
  abstract, contributions, Section 7.6, Section 8, Limitations and Conclusions state the unseen-host result.

## E. Calibration FPR (rule P)
Script `scripts/revision_r1/rule_p_fpr.py` → `reports/revision_r1/rule_p_fpr.json`.
| Runs | Calibration FPR (max) | Evaluation FPR median | Exceeding 1% | Max | Exceedances explained by exact ties |
|---|---|---|---|---|---|
| Benchmark splits, 240 | 0.998% | 0.74% | 93 | 2.71% (TON-IoT) | 4 |
| Unseen hosts, 140 | 0.998% | 0.89% | 47 | 1.69% | 3 |
The audit's tie explanation accounts for only 7 of 140 exceedances; the main cause is that the threshold sits at the edge
of the budget on a finite calibration sample, with larger excursions on TON-IoT (near-identical high benign scores).
Section 5 (Metrics), Section 8, the Table 20 caption and the letter now state that rule P bounds the FPR on the
calibration half only, and report the exceedances.

## F. Privacy
- Proposition 1 and Equation (1) unchanged; citation corrected from "Theorem 21" to "Theorem 20" of Balle et al.
  (AISTATS/PMLR v108 numbering, verified from the PMLR PDF; Theorem 21 in the arXiv version). Opacus implements the same
  formula. No budget recalculated.
- Calibration boundary added (Section 5): calibration records are labeled benchmark records excluded from training, outside
  the DP-protected datasets, with no guarantee of their own; threshold selection is post-processing of the released
  model; the analysis is a post-review partition of the original test sets, and the evaluation half chose no threshold.
- Host/client wording narrowed (Section 3, Limitations, Conclusions, letter): the client-level result concerns one
  mechanism and configuration; host-level mechanisms were not evaluated; client- and host-level protection differ; a
  vacuous group bound is not a demonstrated attack.

## G. Statistical results
No original AUC, F1, p-value, privacy budget, decision rule or verdict changed (459 tests pass, including all earlier
claim tests). The only new numbers come from existing artifacts: Table A5, the rule-P FPR statistics, the
NetFlow single-feature scan (AUC 0.977, `DST_TO_SRC_SECOND_BYTES`; overlap 1 vector) and the evaluation-half
fixed-threshold ΔF1 column of Table 10 (+0.012/+0.072/+0.161 at σ=1; descriptive, no p-value).
Wording corrections: self-supervised conclusion (no dataset-by-privacy claim), tuning ("tuned within the grid", the
learning-rate boundary and proxy-client sizes disclosed), bootstrap (independence of test records, not host or testbed
uncertainty), operational suitability (measured consequences instead of a usability verdict).

## H. Reproducibility
- `REPRODUCE.md`: every revision experiment and analysis command (as run), limitations updated. Not re-executed in this
  round (training); analysis commands were run and their outputs are present.
- `PROVENANCE.md` (release): post-review revision plan 0991dd7 (2026-12-03 13:31 UTC, SHA-256 efecd6b1ac036b2c) and
  calibration split e97a431 (13:38 UTC, 257b1b38a0b53e6a) added, separated from the original plans and correction
  protocols. The first calibrated result was committed at 13:44 (20700d6), after the split.
- `reports/revision_r1/NETFLOW_PROVENANCE.md`: source URLs, RDM bag identifiers, RAiD, eSpace record, file sizes, full
  SHA-1 hashes (match the bag manifests), official row counts (match our cleaning reports), origin (ACCS, UNSW Canberra;
  nProbe conversion by UQ), schema, preprocessing and the v2 → v3 deviation.
- File S1 rebuilt from the release working tree; a clean unzip rebuilds the manuscript with identical text and tables.

## I. Reviewer responses
Reviewer 1: 1.1 tuning boundary and proxy sizes disclosed; 1.2 no dataset-vs-privacy claim; 1.3 post-review status,
privacy boundary, rule P calibration-only bound and exceedances, unseen-host results, mechanism claim removed; 1.4
provenance (same institution and exporter) and NF-BoT-IoT ceiling; 1.5 narrowed client/host statement; 1.6 bootstrap
independence. Reviewer 2: 2.2 ENISA Threat Landscape 2024 added; 2.6 and 2.8 calibration limits and unseen-host
results. Summary list: theorem-number correction. All 15 comments answered (7 pages).

## J. Remaining limitations
Scientific: record-level guarantee only (host-level mechanisms not evaluated); thresholds calibrated on halves of the
benchmark test sets; threshold calibration does not transfer to unseen TON-IoT hosts; tuning within a predefined grid with
a boundary optimum for DP from scratch; NetFlow datasets share institution and extractor; independent attacker
replicates limited by the benchmarks. Editorial: mixed thousands-separator style; figure fonts are Type 3 (renders
correctly; text extraction loses the ε glyph); the commit history is available on request only (author's decision).

## K. Quality gates
| Gate | Status |
|---|---|
| Warm-up explanation corrected and evidence-based | PASS |
| Unseen-host calibration results reported (all splits, models, seeds) | PASS |
| Rule P calibration-only bound and exceedances stated | PASS |
| Calibration privacy boundary stated | PASS |
| Theorem citation corrected; Equation (1) and budgets unchanged | PASS |
| Host/client and other overstatements narrowed | PASS |
| Original results, verdicts and decision rules unchanged | PASS (459 tests) |
| No result artifact modified or deleted | PASS |
| Manuscript builds: no errors, undefined references, missing citations or overfull boxes | PASS (37 pages) |
| Modified pages inspected visually (pp. 17, 26, 35) | PASS |
| Response letter: 15/15 comments, references resolved | PASS (7 pages) |
| Supplementary documentation and provenance | PASS |
| File S1 rebuilds the manuscript identically | PASS |
| Revision commands re-executed end to end | NOT VERIFIED (training not authorized; commands are the ones used) |
| Changes committed | PASS (authorized 2026-12-10; research repo 4951400, release 9fd1be1) |

## L. Final recommendation
**READY AFTER ADMINISTRATIVE CORRECTIONS.** The scientific content is consistent with the stored evidence. The remaining
steps are administrative: the author's review of the response letter, the decision to commit the uncommitted changes in
both folders, and the upload.

## M. Pre-commit checks requested by the author (2026-12-10)
1. Figure 1 caption. The only "untouched" wording was "the same untouched test set". Replaced by: "the same test set,
   which is never used for training or for choosing a round; for the calibrated-threshold analyses, it is split once
   into a calibration half and an evaluation half (Section 5.4)". A label `sec:metrics` was added to Section 5.4. No other
   phrase implies an untouched test set ("held-out test set" in Section 3 and "chosen without test data" for the fixed
   0.5 threshold remain accurate). Section 5.4 now also states that the split was committed before any threshold was
   computed (e97a431, 13:38 UTC; first calibrated result 20700d6, 13:44 UTC).
2. Independent letter check (separate reviewer, not shown the author-side reasoning). All 15 comments answered; every
   number matches the result files; all 23 references resolve. Five wording problems were found and fixed:
   (a) Comment 1.3: calibrated F1 is significantly negative also on Edge-IIoTset at σ=1 and ε=8, not significant on
       Bot-IoT; (b) summary: robustness covers the ten families with stored per-record scores (the 48-test follow-up and
       the 2-test public-contrastive pilot are not covered); the manuscript's Section 5.5 was aligned; (c) Comment 2.8:
       the calibration set is a half of the existing test set, not a new independent holdout; (d) Comment 1.3: Bot-IoT
       no-alert split and the unseen-host exceedances (47 of 140 runs, maximum 1.7%) added; the latter also in Appendix D;
       (e) summary: the 1% budget is "set on the calibration half", with the evaluation exceedance stated.
   Tests: 460 pass (new test `test_letter_check_claims`). Builds clean: manuscript 37 pages, letter 7 pages.

## N. Commit record (2026-12-10, after the author's authorization)
- Research repository: 4951400264648eb7c9b986ab7b3b006fdacb4aa5 (branch jcp-revision-r1); this record added in a
  follow-up commit.
- Release repository: 9fd1be1d55fe520e322ab2b279e69904d0965cfd (new commit; history not rewritten).
- No tags created or modified; nothing pushed, published or submitted.
- Before committing, REPRODUCE.md gained a note labeling the superseded result folders (outputs_public_confirm/,
  outputs_public_srcip/, outputs_public/) as kept for comparison only; File S1 was rebuilt with it.
