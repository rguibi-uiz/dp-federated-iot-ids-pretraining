# Statistical audit (2026-10-27)

All tests below were recomputed from per-seed result files; `tests/test_statistical_consistency.py`
re-derives the main families automatically.

## 1. The "14 comparisons" vs the 12 rows of Table 6

Traced to `reports/PREDECLARED_public_confirmatory.md` and `evaluate_public_confirm.py`. The
pre-declared family has **7 settings × 2 ε = 14** paired tests:

- random 5% and 20% public pools on three datasets: 12 tests, shown in Table 6;
- the TON-IoT source-IP pool (seeds 200–209): **2 tests, part of the family but not displayed in the
  manuscript** (ΔAUC +0.0118 and +0.0108; Holm p = 0.00096 and 0.0031; both gains).

The count of 14 in the abstract, Table 4 and the text is therefore correct, but two of its rows
were missing from Table 6. Fix: add the two rows to Table 6 and say so in the caption. The
separate source-IP test of Section 7 (seeds 300–309, family of 12) is a different, later test.

## 2. Recomputed families

| Family | Size | Pairing | Test | Verdict (recomputed) | Matches report |
|---|---|---|---|---|---|
| Contrastive follow-up (5/10% labels, warm-up 5/10) | 48 | by seed 0–9, same pools | paired t, Holm | no variant meets the rule | yes |
| Contrastive confirmatory (warm-up 5, 5%) | 3 (F1, primary) + 3 (AUC, safety) | seeds 100–129 | paired t, Holm per metric | F1 gain TON-IoT only; AUC losses Edge-IIoTset and Bot-IoT → not confirmed | yes |
| Public pilot (contrastive public) | 2 | seeds 0–4 | paired t, Holm | fail | yes |
| Public confirmatory (supervised) | 14 | seeds 200–209 | paired t, Holm | 14/14 gains → confirmed | yes |
| Public source-IP | 12 | seeds 300–309 | paired t, Holm | 0/3 datasets beat both baselines → not confirmed | yes |

The decision rules were applied as pre-declared. The 30-seed contrastive confirmation used F1 as
primary and AUC as safety, and the TON-IoT F1 gain (+0.067, Holm p < 0.001) does not by itself meet
the "≥ 2 of 3 datasets" rule. The manuscript reports this correctly.

## 3. Issues found in the manuscript text

1. Abstract: "Holm-corrected tests fixed before each experiment". The first grid (20% labels,
   Section 6.1) was **not** pre-declared; its p-values are unadjusted and the text says so in
   Section 6.1, but the abstract overgeneralizes. Fix: "fixed before each confirmatory test".
2. Abstract and method: "exact privacy accounting". The accountants give numerical upper bounds
   (see privacy_audit.md). Fix the wording.
3. Practical significance: on Bot-IoT, statistically significant AUC differences of +0.0003 to
   +0.0007 have no operational meaning (AUC ≈ 0.999 for every method). The text should say so
   explicitly wherever such differences are counted as "gains".
4. Non-significance is reported as "no significant difference detected" throughout; no equivalence
   claims were found. No equivalence margin was pre-declared, so none is claimed.

## 4. Conventions verified

- Sample standard deviation (ddof = 1) in all tables (`summarize.py`, `make_tables.py`).
- Confidence intervals: t-based on the paired differences.
- Wilcoxon signed-rank with n = 10 has a minimum two-sided p of 0.002; reported alongside t-tests,
  never used for decisions.
- Holm implementation checked against a hand-computed reference (`test_holm_reference`).
