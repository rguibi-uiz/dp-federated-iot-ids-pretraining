# Statistical consistency (final audit)

## Plans committed before their runs (git commit time vs earliest result-file time, both UTC)
| Plan | Committed | First result |
|---|---|---|
| PREDECLARED_followup.md | 09:49:37 | 09:53:43 |
| PREDECLARED_confirmatory.md | 10:24:48 | 10:26:59 |
| PREDECLARED_public_pilot.md | 11:01:03 | 11:01:35 (one smoke run before the commit, output not kept; disclosed in the commit) |
| PREDECLARED_public_confirmatory.md | 11:19:56 | 11:20:20 |
| PREDECLARED_public_srcip.md | 14:56:01 | 14:57:08 |
| PLAN_2026-10-27_audit_corrections.md (corrected re-execution, exploratory additions) | 18:27:58 | 18:28:05 |
The first grid (20% labels) had no plan; the manuscript says so.

## Families (recomputed from per-seed files by `tests/test_statistical_consistency.py` and the evaluators)
| Family | Definition in plan | Size | Pairing | Verdict (orig / corrected) |
|---|---|---|---|---|
| Contrastive follow-up | 8 variant×fraction pairs × 3 datasets × {F1, AUC} | 48 | seeds 0–9 | not passed |
| Contrastive confirmatory | warm-up 5, 5% labels; F1 primary (3), AUC safety (3) | 3 + 3 | seeds 100–129 | not confirmed (F1 gain TON-IoT only; AUC losses Edge-IIoTset, Bot-IoT) |
| Public pilot | public contrastive − scratch, AUC, ε = 8, 2 datasets | 2 | seeds 0–4 | failed |
| Public confirmatory | 7 settings (6 random pools + TON-IoT source-IP pool) × ε ∈ {3, 8} | 14 | seeds 200–209 | confirmed / confirmed |
| Source-IP | 3 datasets × ε ∈ {3, 8} × {vs public-only, vs scratch} | 12 | seeds 300–309 | not confirmed / not confirmed |
The 14-test family is exactly 12 random-pool comparisons plus 2 TON-IoT source-IP comparisons, as written in
`PREDECLARED_public_confirmatory.md` ("7 settings × 2 ε = 14").

## Interpretation fixes applied to the manuscript
- "as accurate as" (public-only vs public + DP) → observed difference with its range and "no improvement detected";
  no equivalence test was pre-declared, so no equivalence is claimed.
- Bot-IoT gains of +0.0003 to +0.0010 AUC are reported as statistically significant but practically negligible.
- Exploratory p-values (masked reconstruction, linear probe, α sensitivity) are labeled unadjusted.
