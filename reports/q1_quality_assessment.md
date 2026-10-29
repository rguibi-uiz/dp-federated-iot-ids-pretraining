# Q1 quality assessment (independent, 2026-10-29)

Branch `q1-final-quality-audit`, starting from tag `submission-candidate-2026-10-29` (commit 3fc11c1, unchanged).
Scores are 0–10 for a Q1 security/IoT venue. Each score rests on the evidence cited; no score reflects intended future work.

| # | Category | Score | Evidence | Main weakness |
|---|---|---|---|---|
| 1 | Problem relevance | 8 | DP federated IDS is active; the rejected IEEE version showed reviewers care about end-to-end DP | Benchmark-only setting |
| 2 | Novelty / contribution | 6 | First (in the cited FL-IDS literature) leakage-controlled comparison of SSL vs public pretraining under DP, with a public-only baseline | Contribution is evaluative and mostly negative; no new algorithm |
| 3 | Privacy correctness | 8 | Proposition 1 re-checked: add/remove adjacency, public m_k, Poisson sampling, noised empty batches, adaptive composition, max_k over clients; 15,900 client budgets recomputed; RDP and PRV agree | Restrictions (cleaned benchmark, honest-but-curious server, secure_mode off) limit scope; stated explicitly |
| 4 | Methodological rigor | 8 | Dedup before split, public-only preprocessing, fixed-round release, pre-declared plans with git timestamps | Public-pool machine choice used class counts of all training data (disclosed) |
| 5 | Experimental design | 7 | 3 datasets, random and source-IP public pools, ε∈{3,8}, α sweep, 30-seed confirmatory runs | Test sets not machine-disjoint; binary tasks only; 10 simulated clients |
| 6 | Statistical analysis | 8 | Paired t-tests, Holm within pre-declared families (48, 3+3, 2, 14, 12); descriptive results labeled as such | No equivalence tests; Δ_private≈0 is descriptive (now worded so) |
| 7 | Numerical integrity | 9 | `scripts/numerical_audit.py`: 24/24 VERIFIED; Table 10 regenerated from re-executed runs | — |
| 8 | Reproducibility | 9 | 103 tests pass; 4/4 bit-exact reproductions; manifest, lock file, REPRODUCE.md; env-var paths | Repository URL not yet public (author action) |
| 9 | Operational relevance | 6 | PR-AUC, TPR@1%FPR, precision at simulated 1% prevalence, seed dispersion | Threshold not calibrated; prevalence simulated by subsampling |
| 10 | Related work & references | 7 | 48 cited works; 21 DOIs verified/added via Crossref; novelty claim narrowed to cited FL-IDS studies | 16 entries (mostly ML conference papers without Crossref DOIs) still need manual metadata check |
| 11 | Writing clarity | 8 | Abstract 200 words; RQ-structured discussion; Δ_init / Δ_private defined and used consistently | Dense methods section |
| 12 | Presentation (figures/tables/LaTeX) | 8 | 19 pages, 0 overfull/undefined warnings, TikZ design figure | Table 10 at footnotesize |
| 13 | Limitations honesty | 9 | §9.5 lists every known restriction incl. test-machine overlap (80–84%) | — |

**Overall: 7.8/10.** Credible for a strong MDPI venue (Sensors) now; for a Q1 security journal, a major revision asking for a machine-disjoint test and threshold calibration is the most likely outcome.

## Privacy wording fixed in this round
- §7 intro: "calibrate σ to reach exactly ε=3 or ε=8" → "calibrate σ so that the worst-case client's RDP-derived upper bound does not exceed the target budget (ε=3 or ε=8)".
- §7.4: "matches the public model alone (−0.001 to +0.001)" → "differs from the public model alone by −0.001 to +0.001 (descriptive; no equivalence test)".
- Grep for "exactly", "secure training", "full privacy", "protected training data": remaining "exactly" uses are mathematical (each record in exactly one client; metrics reproduced exactly) and correct.

## Δ_init vs Δ_private
Already defined in §7 and reported separately in Tables 8–9 and the abstract; no change needed.

## Novelty sentence
"None of the works we found compares…" narrowed to "Among the federated IoT intrusion-detection studies cited above, we found none that…", with a pointer to Tramèr & Boneh (2021) for the strong-baseline argument in DP image classification. No new references added.
