# Final review (audit 2026-10-27, branch audit-2026-10-27)

## A. Executive verdict
- **Scientifically valid?** Yes, within the stated scope: three public benchmarks, binary detection, a simulated
  10-client federation, random test splits, public pools carved from the same datasets.
- **Privacy guarantee defensible?** Yes for the corrected public-data experiments (Proposition 1): record-level DP per
  client over the cleaned benchmark, with stated exclusions. The original public runs did **not** satisfy it
  (private statistics in preprocessing). Setup A gives only a conditional guarantee, as the paper says.
- **Reproducible?** Yes: deterministic runs (4/4 reproduced bit-exactly), manifest of 2,310 runs, generated tables
  and figures, and 62 passing tests. All three raw files match the authors' releases (TON-IoT verified byte-for-byte on 2026-10-28).
- **Conclusions supported?** Yes. No pre-declared verdict changed after the corrections; new results (second SSL
  objective, linear probe, α sensitivity, operational metrics) are labeled exploratory.
- **Ready for submission?** After administrative items (Section J).
- **Unresolved:** machine-disjoint test sets, external public data, threshold calibration, empirical privacy
  attacks, DOIs for inherited references, IoT-hardware measurements.

## B. Critical issues
| # | Issue | Evidence | Action | Verification | Remaining risk | Status |
|---|---|---|---|---|---|---|
| 1 | Private statistics in public-data preprocessing broke "end-to-end DP" | privacy_audit.md §2 rows 4–5 | public-only preprocessing; R1/R2 re-executed with same seeds | test_preprocessing_privacy, test_privacy_boundary; decisions unchanged | benchmark-level construction still uses all records (disclosed) | FIXED |
| 2 | "Exact" accounting overclaim | Opacus source: numerical upper bounds | wording; Proposition 1 | test_manuscript | — | FIXED |
| 3 | 14-test family showed 12 rows | statistical_audit.md §1 | 2 rows added to Table 7 | test_statistical_consistency | — | FIXED |
| 4 | Abstract implied all tests pre-declared | first grid had no plan | wording | manual | — | FIXED |
| 5 | TON-IoT version | 211,043 records vs 461,043 reported in some papers | file re-downloaded from the authors' official folder: byte-identical; manuscript states the version and the difference with earlier reports | dataset_provenance.md (SHA-256) | comparability with studies that used the older version | FIXED |
| 6 | Negative SSL result tied to one objective | — | masked reconstruction (E1), linear probe (E2) | outputs + tests | other objectives untested | PARTIALLY FIXED |
| 7 | Only balanced AUC/F1 | — | PR-AUC, TPR@1%FPR, 1% prevalence (Table 10) | realistic_ids_evaluation.md | threshold uncalibrated | PARTIALLY FIXED |
| 8 | Costs claimed, not measured | — | E4 (Table 11) | deployment_costs.json | no IoT hardware | PARTIALLY FIXED |
| 9 | Test split not machine-disjoint | split_validation.md | disclosed | — | generalization to unseen machines only partly assessed | UNRESOLVED |
| 10 | Empty Poisson batch skips noise in Opacus | optimizer.py pre_step | bounded in δ_e < 1e-15 | privacy_proof.md | — | FIXED |
| 11 | No regression tests | — | 62 tests | pytest | tests are necessary, not sufficient | FIXED |

## C. Scientific changes
Preprocessing fitted on public data only for all public-data experiments; raw pre-imputation features saved and
row-aligned; source-IP pool search made faster with identical output; formal privacy proposition with exclusions;
corrected re-execution of both public tests; second SSL objective; linear probe; α sensitivity; operational metrics
and prevalence analysis; cost measurements; TON-IoT version verified against the authors' folder and stated; three
verified references added.

## D. Original vs corrected results (public data, ε = 3, AUC; full table: Appendix Table A2)
| Setting | Public + DP (orig → corr.) | Public only (orig → corr.) | Verdict |
|---|---|---|---|
| Edge-IIoTset, random 5% | 0.9081 → 0.9083 | 0.9081 → 0.9087 | confirmed → confirmed |
| TON-IoT, random 5% | 0.9867 → 0.9873 | 0.9863 → 0.9873 | confirmed → confirmed |
| Edge-IIoTset, other machines | 0.7585 → 0.7489 (features 29 → 16) | 0.6008 → 0.6418 | not confirmed → not confirmed |
| TON-IoT, other machines | 0.9794 → 0.9782 (35 → 27) | 0.9398 → 0.9371 | not confirmed → not confirmed |
Changes come only from the preprocessing refit; seeds, pools, partitions and σ are identical.

## E. Differential privacy verdict
Protected: each private client dataset D_k of the cleaned benchmark, add/remove one record, q_k public. Mechanism:
Poisson-subsampled Gaussian (C = 1), composed over every executed step of the client across rounds, RDP→(ε, δ),
δ = 1e-5 (+ δ_e < 1e-15); ε = 3 or 8 for the worst client (RDP), PRV slightly lower. Server sees every local model
of selected clients. Excluded: raw records before benchmark construction; unlabeled pools in setup A; original public
runs; changing client sizes; floating-point attacks; malicious server or collusion.

## F. Experiment status
Completed: main grid, follow-up, confirmatory, public pilot, public confirmatory (original + corrected), source-IP
(original + corrected), E1–E4. Reproduced: 4 sampled runs. Invalidated: original public runs as end-to-end DP
(kept for comparison). Failed: none. Not run (resources/data): three-way machine-disjoint splits, external public
datasets, empirical privacy attacks, multiclass tasks, IoT hardware.

## G. Manuscript status
`paper/main.tex` → `paper/main.pdf` (submission, line numbers) and `paper/main_reading.pdf`; tables
`paper/make_tables.py`, figures `paper/make_figures.py` and `paper/figures/fig_design.tex`; `paper/build.sh`:
18 pages, 0 errors, 0 undefined references, 0 overfull boxes.

## H. Reproducibility status
Environment in repository_inventory.md; raw-file and dataset hashes in dataset_provenance.md and
manifests/manifest_meta.json; seeds in the manifest and plans; run commands in the runner docstrings, `run_*.sh` and
`paper/build.sh`; tests: `python -m pytest tests` → 62 passed. Known limits: CPU-only determinism verified on this
machine; the raw data are not redistributed.

## I. Reviewer reports

### Reviewer A (differential privacy) — MINOR REVISION
Assessment: the guarantee is now stated precisely and matches the implementation; per-client accounting with two
accountants and calibration to a target ε is sound; the empty-batch deviation is handled. Major: none blocking.
Minor: (1) the guarantee is over a cleaned benchmark whose construction uses all records, including the class counts
used to choose public machines; this is disclosed but limits the claim; (2) treating client sizes as public is
standard but should be stated next to every ε, not only in Section 3; (3) secure-mode noise was off; (4) no
empirical audit at ε = 3. Required: none beyond wording. Risk: readers may still read "end-to-end" as covering raw data.

### Reviewer B (ML methodology) — MAJOR REVISION
Assessment: unusually careful evaluation with pre-declared tests, Holm correction and honest negatives; the
contribution is empirical, not methodological. Major: (1) the "public" pools are carved from the same benchmark, so
RQ2 is not answered for genuinely external public data, which is the realistic case; (2) test sets are random splits,
not machine-disjoint; (3) the second SSL objective and the linear probe are exploratory with unadjusted p-values and
5–10 seeds; (4) one small MLP and binary labels limit the negative SSL claim. Minor: the first grid was not
pre-declared; Bot-IoT differences are practically null. Required: an external public dataset or a stronger statement
of scope; machine-disjoint evaluation where metadata allow. Risk: the SSL negative result may not transfer to larger
models or multiclass detection.

### Reviewer C (IoT security) — MAJOR REVISION
Assessment: the operational metrics are a valuable correction to AUC-only reporting, and the leakage audit is useful
to the community. Major: (1) at a 1% attack rate the private detectors reach ≤ 0.08 (Edge-IIoTset) and ≤ 0.18
(TON-IoT) precision with an uncalibrated threshold, so no practical detector is demonstrated; (2) results on TON-IoT
are not directly comparable with studies that used the older 461,043-record file; (3) costs come from a workstation
CPU, not a gateway; (4) binary detection only.
Minor: Bot-IoT is saturated and adds little. Required: threshold calibration on validation data and at least one
measurement on gateway-class hardware, or explicit scoping as an evaluation-methodology paper. Risk: practitioners may
over-read the AUC tables.

## J. Final editorial recommendation: READY AFTER MINOR ADMINISTRATIVE CORRECTIONS
The scientific content is valid and reproducible within its stated scope, every claim traces to an artifact, and
remaining limitations are disclosed. Before submission: (1) add the repository URL; (2) add DOIs to the references and
confirm the CRC chapter title; (3) all authors read and approve, including the AI-use statement; (4) do not upload
`paper/preview_tex/`. Reviewers B and C indicate that a strict Q1 venue would likely ask for external public data,
machine-disjoint tests and threshold calibration; at Sensors these are more likely to be minor-to-major revision
requests than grounds for rejection, and they are stated as limitations rather than hidden.
