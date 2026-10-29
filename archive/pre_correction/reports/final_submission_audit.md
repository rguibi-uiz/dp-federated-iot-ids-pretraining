# Final submission audit (branch submission-candidate, 2026-10-29)

## Issue register
| ID | Sev. | Concern | Evidence | Action | Files | Verification | Status |
|---|---|---|---|---|---|---|---|
| S1 | High | "None of the detectors would be usable" contradicted by Bot-IoT | Table 10: Bot-IoT private 0.75–0.88 precision at simulated 1% | 4 passages rewritten per dataset; abstract adds Bot-IoT range; deployment-suitability caveat | paper/main.tex | test_operational_claims.py + manual reading | RESOLVED |
| S2 | Med. | Floating-point ⌊1/q⌋ steps (98 client-runs one step short) | accountant counts executed steps; step count depends only on m_k; Proposition states ⌊1/q_k⌋ | Case A: historical runs valid, not rerun; opt-in `HP["exact_steps"]` (integer ⌈m/B⌉); integer `batches_per_epoch`; one-sentence note in §5.2; REPRODUCE.md | fedcssl/train.py, paper/main.tex, REPRODUCE.md | 27 tests; truncated run reproduced bit-exactly in default mode | RESOLVED |
| S3 | Med. | Public-only wording beyond evidence ("adds nothing", "no detectable improvement", "always beat") | Δ_private on random pools descriptive, not in a family | rephrased as observed differences, no equivalence claim; "all 14 pre-declared comparisons" | paper/main.tex | manual | RESOLVED |
| S4 | Low | Residual "end-to-end"/"strong privacy" phrasing | 3 occurrences | scoped to "all private records" / ε = 3 | paper/main.tex | grep: 0 "end-to-end" | RESOLVED |
| S5 | Low | Missing DOIs; CRC title | Crossref | 11 DOIs added after manual review; Nosek corrected to PNAS; Zhu false match rejected; CRC title = registered "Scalable IoT anomaly detection"; undefined `month` removed | paper/refs.bib | bibliography_audit.csv; 0 BibTeX warnings | RESOLVED (16 entries have no Crossref DOI, mostly NeurIPS/ICML/ICLR/USENIX; 8 arXiv) |
| S6 | Low | Figure 4 label overlap; Table A2 † undefined | rendered PDF | label offset; caption note | paper/make_figures.py, main.tex | visual | RESOLVED |
| S7 | — | Proposition 1 vs implementation | code + tests | re-checked, unchanged (see C) | — | test_privacy_mechanism.py, test_sampling_steps.py | RESOLVED |
| S8 | — | Table 10 | re-verified from artifacts | unchanged | — | test_operational_metrics.py, test_table_artifacts.py | RESOLVED |
| L1–L6 | — | Benchmark-derived public pools; test not machine-disjoint (80–84% private machines); uncalibrated threshold; binary task; no empirical attack; workstation costs | — | stated in the paper | — | — | DOCUMENTED LIMITATION |
| A1 | — | Repository URL placeholder | — | REPRODUCE.md prepared; URL not invented | — | test_manuscript.py (only placeholder) | ADMINISTRATIVE BLOCKER |
| A2 | — | Co-author approval of text and AI-use statement | — | — | — | — | ADMINISTRATIVE BLOCKER |

## A. Executive verdict
The manuscript is scientifically valid within its stated scope and reproducible; the remaining blockers are
administrative (repository URL, co-author approval). Corrected in this round: operational conclusions now distinguish
Edge-IIoTset/TON-IoT (low precision at a fixed threshold) from Bot-IoT (high precision), with an explicit
deployment-suitability caveat; the floating-point step behaviour is documented, preserved for reproduction and
fixable by an opt-in exact mode; public-only and privacy-scope wording narrowed; 12 DOIs added or corrected; two
small figure/table issues.

## B. Scientific corrections
Operational claims (abstract, contributions, §8, §9.3, conclusions); §5.2 step-count sentence; public-only wording
(abstract, contributions, §6.1, §7.2, conclusions); privacy-scope wording (§2.4, §7 intro, §9.4); bibliography;
Figure 4 labels; Table A2 caption. No numerical result changed.

## C. Privacy verdict: VALIDATED UNDER EXPLICIT RESTRICTIONS (unchanged)
Record-level (ε, δ)-DP of the full server transcript (schedule, every returned local model, broadcasts, final model)
for one record of one client's dataset in the cleaned benchmark, add/remove adjacency, parameters fixed by public
declared sizes; ε_worst ≤ 3 or 8 (RDP; PRV ≈ 2.75 / 7.3), δ = 10⁻⁵. Re-checked in code: q_k, steps (⌊1/q_k⌋), scaling
(⌊m_k/⌊1/q_k⌋⌋), σ (from {m_j} and the schedule), aggregation weights (m_k), selection (pre-drawn, data-independent),
optimizer (fixed hyperparameters) are all public functions; empty batches are noised and accounted. Exclusions:
benchmark construction incl. m_k and source-machine choice; unlabeled pools (setup A, conditional); original public
runs; ideal-randomness assumption (secure mode off); malicious server; collusion.

## D. Sampling-step audit
Root cause: `UniformWithReplacementSampler` runs int(1/sample_rate) batches; for q = 1/105, 1/q = 104.99999999999999.
Affected: 98 of 15,900 client-runs (all in calibrated public-data runs), one step fewer per epoch than ⌈m_k/64⌉.
Privacy impact: none on validity — the accountant counted executed steps, the count is a function of m_k only, and
σ was calibrated for ⌈m_k/64⌉ steps, so those clients' ε lies slightly below target. Case A: historical experiments
valid, **not rerun**. Correction: `batches_per_epoch` in integer arithmetic; `HP["exact_steps"]=True` forces exactly
⌈m_k/64⌉ steps; default `False` reproduces every reported result (verified bit-exactly on a run with a truncated
client). Tests: multiples of 64, m ∈ {1, 2, 63, 64, 65, 127–129, 6700, 6720, 6721}, empty batches, record-value
independence.

## E. Operational-metrics verdict
Table 10 valid (re-verified by tests against `results/table10_rerun/` and the generator). Conclusions changed only in
interpretation: low precision at a fixed threshold on Edge-IIoTset (≤ 0.08) and TON-IoT (≤ 0.18) for private models;
Bot-IoT 0.75–0.88 (private) and 0.98 (non-private, random pool); simulations do not establish deployment suitability.

## F. Statistical verdict
Unchanged and consistent with the plans (`reports/final_audit/statistical_consistency.md`): families of 48, 3+3, 2,
14 (12 random + 2 TON-IoT source-IP) and 12; Holm correction; verdicts as reported.

## G. Reproducibility status (executed in this round)
- `python scripts/reproduce_check.py` → 4/4 REPRODUCED, max |diff| = 0 (default mode).
- Truncated-step run `outputs_public_srcip_v2/toniot/pub_sup_eps3/seed_309` re-executed → max |diff| = 0.
- `python -m pytest tests` → **103 passed** in 141.5 s.
- `python scripts/numerical_audit.py` → 24/24 VERIFIED.
- `python scripts/verify_bibliography.py --apply` (+ manual review) → see bibliography_audit.csv.
- `paper/build.sh` → both PDFs, 0 errors, 0 undefined references, 0 overfull boxes, 0 BibTeX warnings.
Instructions: `REPRODUCE.md`. Incomplete: no public URL; raw data must be obtained from the authors.

## H. Manuscript status
`paper/main.tex` → `paper/main.pdf` (submission, line numbers) and `paper/main_reading.pdf`; 19 pages; abstract 200
words. Do not upload `paper/preview_tex/`.

## I. Remaining blockers
Scientific: none blocking; limitations L1–L6 documented. Administrative: repository URL (A1); co-author approval
including the AI-use statement (A2).

## J. Final reviewer reports
**Reviewer A — Differential privacy: MINOR REVISION.** Major: none. Minor: say where m_k comes from next to every ε;
note secure randomness off in the abstract-level scope only if the journal requires it. Residual: no empirical audit;
raw-data DP not provided. Required: none beyond optional wording.

**Reviewer B — ML and statistics: MAJOR REVISION** (scope). Major: benchmark-derived public pools (external public data
untested); test not machine-disjoint; exploratory SSL additions with 5–10 seeds; one architecture, binary labels. Minor:
Bot-IoT effects practically null. Residual: generalization of the SSL negative result. Required: none for validity;
scope is stated.

**Reviewer C — IoT security: MINOR REVISION.** The operational interpretation is now dataset-specific and consistent
with Table 10; deployment claims are appropriately withheld. Major: none remaining for validity. Minor: threshold
calibration not attempted; workstation-only costs. Residual: unseen-machine evaluation absent. Required: none.

## K. Final editorial recommendation: B. READY AFTER ADMINISTRATIVE CORRECTIONS
Scientific validity: established within the stated scope; privacy proposition consistent with the code. Reproducibility:
executed checks pass; instructions complete except the URL. Journal fit: Sensors (IoT security, privacy-preserving
learning). Novelty: methodological (leakage-controlled evaluation, public-only control), not a new algorithm. External
validity: limited and disclosed. Administrative readiness: blocked by the repository URL and author approval only.
