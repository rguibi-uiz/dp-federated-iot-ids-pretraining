# Table 10 audit

## Sources
- Original Table 10 (October 28): `reports/corrected_summary.json` ← `outputs_public_*_v2/**/seed_*_scores.npy`
  (float16 scores) and the stored per-run confusion matrices (argmax on float32 logits).
- Re-executed runs (this audit): `results/table10_rerun/` — float32 scores and the exact argmax decisions for all
  240 runs (6 settings × 4 models × 10 seeds). **All 240 re-executions reproduced the stored metrics exactly**
  (max |difference| = 0; `table10_reproduction.json`), so these are the same trained models.

## Definitions verified in code
- Decision: `logits.argmax(1)` = class 1 iff p(attack) > 0.5 (a tie at exactly 0.5 → benign). Softmax probability,
  not a logit or sigmoid threshold.
- TPR@1%FPR: max TPR over sklearn `roc_curve` points with FPR ≤ 0.01; for every run the threshold attains exactly
  that TPR with FPR ≤ 0.01 (empirical, no interpolation).
- Simulated 1% prevalence: all benign test records kept, ⌊0.01/0.99·n_benign⌉ attack records drawn without
  replacement, 50 repetitions per run (generator seeded with the run seed); actual prevalence 0.9865%–1.0076%.
  Repetitions are averaged within a run; the 10 runs are the statistical units. The same test records are shared
  across seeds (one test split), so seeds are not independent test samples.

## Findings
1. **Float16 inconsistency (fixed).** Precision/F1 at 1% were computed from float16 scores with `>= 0.5`, which differs
   from the stored decisions in 39 of 1,799,840 test decisions. Recomputed from the exact decisions:
   max |Δ precision at 1%| = 0.0012, max |Δ F1 at 1%| = 0.002; FPR and recall unchanged (they came from the stored
   confusion matrices). No conclusion changes.
2. **Aggregation (explained, now shown).** The reported value is the mean over seeds of per-seed precision (B ≈ C).
   It can be far above the precision implied by mean rates or by pooled confusion matrices (A = D), because the
   uncalibrated threshold makes the FPR vary across seeds; e.g. Edge-IIoTset non-private, random 5%: per-seed FPR
   0.002–0.545, mean precision 0.155 vs pooled 0.029. This is the expected inequality E[f(TPR,FPR)] ≠ f(E[TPR],E[FPR]),
   verified on the data (`table10_metric_reconciliation.csv`), not an error. Table 10 now reports both.
3. **Degenerate models (now disclosed).** With public data from other machines, 1 (scratch) and 2 (public + DP) of the
   10 Edge-IIoTset DP models label ≥ 99% of benign records as attacks (FPR = 1.000). Table 10 has a column for this.

## Specific cases requested
| Case | FPR | Recall | Precision at 1%: mean over seeds / pooled / from mean rates |
|---|---|---|---|
| Edge-IIoTset random 5%, DP scratch | 0.185 | 0.732 | 0.069 / 0.038 / 0.038 |
| Edge-IIoTset random 5%, Public + DP | 0.118 | 0.723 | 0.083 / 0.058 / 0.058 |
| Edge-IIoTset random 5%, Non-private | 0.284 | 0.838 | 0.155 / 0.029 / 0.029 |
| TON-IoT random 5%, Public + DP | 0.051 | 0.980 | 0.164 / 0.163 / 0.163 |
| Edge-IIoTset other machines, Public + DP | 0.526 | 0.767 | 0.023 / 0.015 / 0.015 |

## Correction status
Table 10 regenerated from the exact decisions with the added "Pooled" and "Degen." columns; caption and text describe
the simulated prevalence, the fixed uncalibrated threshold and the aggregation. The abstract's figures (≤ 0.08 and
≤ 0.18 mean precision for private models) are unchanged by the recomputation.
