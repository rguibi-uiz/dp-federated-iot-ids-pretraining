# Final scientific validation report (branch final-scientific-corrections, 2026-10-29)

## A. Executive summary
- **Corrected.** (1) The privacy mechanism: q, steps, gradient scaling, σ calibration and FedAvg weights now depend
  only on public declared sizes, and empty Poisson batches are noised; outputs are bit-identical on the benchmark.
  (2) Proposition 1 rewritten: protected domain, public quantities, adjacency without fixed sizes, full server
  transcript, exclusions. (3) Table 10 recomputed from exact decisions, with pooled precision and degenerate-seed
  counts. (4) Machine-separation wording (test machines are mostly private machines). (5) Overstated wording
  ("as accurate", "end-to-end", "realistic", "equals the target"). (6) Figure 1. (7) 44 bibliography entries
  ("Proceedings of the Proceedings"). (8) One stale in-text number (+0.027 → +0.026).
- **Verified.** 15,900 per-client budgets recomputed exactly; all calibrated runs ε_RDP ≤ target; 240 Table 10 runs and
  4 sampled runs re-executed bit-exactly; every table regenerates exactly; 11 in-text claims recomputed; plans
  committed before their runs; 73 tests pass; clean build.
- **Remaining.** Repository URL (submission blocker); DOIs and confirmation of the CRC chapter title; co-author
  approval of the text and AI statement. Scientific limitations, all disclosed: public pools carved from the same
  benchmarks, test sets not machine-disjoint, threshold not calibrated, binary task, no empirical privacy attack, no
  IoT-hardware measurements.
- **Ready?** Ready after minor administrative corrections (Section J).

## B. Differential privacy verdict: VALIDATED UNDER EXPLICIT RESTRICTIONS
Protected unit: one record of one client's private dataset in the cleaned benchmark. Adjacency: add/remove one record,
any dataset size. Privacy domain: given the public protocol output (public pool, other clients' data, test set,
public preprocessing, declared sizes m_k, hyperparameters, data-independent schedule, public initialization).
ε: worst client ≤ 3 or ≤ 8 (RDP upper bound), PRV upper bound ≈ 2.75 / 7.3; δ = 10⁻⁵ (setup A: ε ≈ 22–26 conditional
on the unlabeled pools). Sampling: Poisson, q_k = 1/⌈m_k/64⌉, ⌊1/q_k⌋ steps per epoch (equal to ⌈m_k/64⌉ except in 98
client-runs where floating point lowers it by one; accounted as executed). Accounting: persistent per-client RDP and
PRV accountants over executed steps. Server observations: schedule, every returned local model, broadcasts, final
model. Formal guarantee: Proposition 1 with proof sketch (`server_transcript_proof.md`). Exclusions: benchmark
construction (incl. m_k and source-machine choice), unlabeled pools in setup A, the original public runs, secure-RNG
attacks, malicious server, collusion. Residual risk: no raw-record DP; no empirical attack.

## C. Table 10 audit
See `table10_audit.md`. Original vs recomputed: FPR and recall identical; precision at 1% max |Δ| = 0.0012; F1 at 1%
max |Δ| = 0.002. Explanation: float16 scores (39 flipped decisions) for the prevalence columns; the large gaps to
mean-rate precision are seed heterogeneity under nonlinear averaging, verified on the data. Status: corrected and
extended (pooled precision, degenerate seeds).

## D. Experimental audit
| Category | Runs |
|---|---|
| Verified original runs | 2,310 stored runs (manifest) |
| Reproduced (re-executed, exact) | 4 sampled + 240 Table 10 runs |
| Corrected runs | public confirmatory and source-IP tests re-executed with public-only preprocessing (600 runs) |
| Invalid as end-to-end DP | original public runs (`outputs_public_confirm`, `outputs_public_srcip`); kept for Appendix B |
| Missing artifacts | none required by the manuscript; float32 scores of the original public runs were never saved (replaced by re-execution) |
| Unverified claims | none in the manuscript text checked by `numerical_audit.py`; reference DOIs not verified |

## E. Manuscript changes (paper/main.tex and generated files)
Section 3 (threat model, Proposition 1, proof, exclusions) rewritten; Section 5.2 (DP parameters from declared sizes,
calibration ≤ target, independent recomputation); Section 7.2–7.3 (no equivalence wording; machine-overlap facts);
Section 8 and Table 10 (simulated prevalence, aggregation, degenerate models, pooled column); abstract, contributions,
conclusions (wording); Figure 1 (preprocessing location, guarantee scope); refs.bib (44 booktitles). Generated:
paper/tables/*, paper/figures/*.

## F. Statistical validation (`statistical_consistency.md`)
Families: contrastive follow-up 48 (not passed), contrastive confirmatory 3+3 (not confirmed), public pilot 2 (failed),
public confirmatory 14 = 12 random-pool + 2 TON-IoT source-IP (confirmed, original and corrected), source-IP 12 (not
confirmed, original and corrected). Holm-adjusted p-values and 95% CIs in Tables 7, 8, A1 and in the decision reports.
Verdict: consistent with the pre-declared plans.

## G. Test results
`python -m pytest tests` → **73 passed** (2 min 27 s) on 2026-10-29. Scope and limits: `test_documentation.md`.

## H. LaTeX status
`paper/main.tex` → `paper/main.pdf` (submission, line numbers) and `paper/main_reading.pdf`, 19 pages; build with
`paper/build.sh`: 0 errors, 0 undefined references or citations, 0 overfull boxes. Remaining: MDPI template
placeholders (DOI, dates) by design; repository-URL placeholder; `paper/preview_tex/` must not be uploaded.

## I. Final peer review

**Reviewer 1 — Differential privacy: MINOR REVISION.** The mechanism now matches the analysed one: parameters are
data-independent, empty batches are noised, the transcript argument handles other clients' adaptive dependence
correctly, and accounting is reproducible. Major: none. Minor: state m_k's status (public, part of the excluded
benchmark construction) next to every ε; secure randomness is off; the guarantee is over the cleaned benchmark, not
raw traffic. Remaining limitation: no empirical audit at ε = 3.

**Reviewer 2 — Machine learning and statistics: MAJOR REVISION.** Strengths: pre-declared families verified against
version control, paired designs, Holm correction, exact reproduction, honest negatives, operational metrics
reconciled. Major: (1) public pools are carved from the same benchmarks, so the realistic case (external public data)
is not tested; (2) test sets are not machine-disjoint; (3) masked reconstruction, linear probe and α sensitivity are
exploratory with 5–10 seeds; (4) one small MLP, binary labels. Minor: Bot-IoT effects are practically null; the first
grid was not pre-declared. Required: external public data or a narrower title/scope statement. Risk: SSL conclusions
may not transfer to other architectures or multiclass tasks.

**Reviewer 3 — IoT security: MAJOR REVISION.** Strengths: leakage audit, source-machine analysis with an explicit
overlap matrix, operational metrics with pooled and degenerate-model reporting, measured costs. Major: (1) no model is
usable at a simulated 1% attack rate with the fixed threshold, and no threshold calibration is attempted; (2) no
unseen-machine test; (3) costs measured on a workstation, not a gateway. Minor: TON-IoT results are not directly
comparable with studies using the older 461,043-record file. Required: threshold calibration on validation data, or an
explicit framing as an evaluation-methodology study (which the manuscript largely adopts).

## J. Editorial recommendation: READY AFTER MINOR ADMINISTRATIVE CORRECTIONS
The success criteria are met: the privacy proposition is consistent with the implementation and verified operationally;
accountant inputs are verified; the server transcript is addressed; Table 10 is reconciled from raw decisions; numerical
claims trace to artifacts; preprocessing respects the stated boundary; statistics follow the plans; claims are narrowed
to the evidence; the build is clean; limitations are disclosed; no original artifact was destroyed (original public runs
retained and compared). Administrative blockers before submission: repository URL; reference DOIs and the CRC chapter
title; co-author approval including the AI-use statement. Reviewers 2 and 3 expect major-revision requests at a strict
Q1 venue for scope reasons (external public data, machine-disjoint tests, threshold calibration); these are stated as
limitations, not hidden, and are not errors in the reported results.
