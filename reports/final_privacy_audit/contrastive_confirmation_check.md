# Contrastive confirmation check (final audit, 2026-10-30/31; values after correction v2)

## Plan (`reports/PREDECLARED_confirmatory.md`, committed 2026-10-27 10:24 UTC in `3b7b193`, before any run)
- Fed-CSSL-DP with contrastive warm-up 5 vs FedAvg+DP; 5% labels; σ = 1; seeds 100–129; round-30 release.
- Primary: paired ΔF1, two-sided paired t-test, Holm over 3 datasets. Secondary (safety): paired ΔAUC, same procedure.
- **Confirmed** if ΔF1 > 0 is significant in ≥ 2 of 3 datasets **and** there is no *significant* AUC loss on those datasets.
- Unchanged by both corrections. Deviation to disclose: the plan's design says "data_clean/ splits, unchanged". The splits and seeds are unchanged, but since correction v2 the features of these runs are fitted on the unlabeled pools (Section 4.3).

## Result (corrected Bot-IoT data, unlabeled-pool preprocessing; `reports/confirmatory_decision.md`)

| Dataset | ΔF1 (Holm p) | ΔAUC (Holm p) | Recall FedAvg+DP → warm-up | FPR | ΔPR-AUC (descriptive) | Seeds with higher F1 |
|---|---|---|---|---|---|---|
| Edge-IIoTset | +0.012 (0.453) | −0.023 (0.001) | 0.640 → 0.645 | 0.438 → 0.438 | −0.022 | 15/30 |
| TON-IoT | +0.070 (<0.001) | +0.008 (0.104) | 0.729 → 0.805 | 0.181 → 0.132 | −0.013 | 19/30 |
| Bot-IoT | +0.162 (<0.001) | −0.002 (0.586) | 0.710 → 0.845 | 0.186 → 0.109 | −0.004 | 25/30 |

**Verdict under the unchanged rule: CONFIRMED** (TON-IoT and Bot-IoT).
- History: not confirmed in the first, leaky analysis; confirmed after correction v1; still confirmed after v2.

## Checks
- **Recall and FPR vs confusion matrices:** recomputed from the stored tp/fp/tn/fn of all 180 runs; 0 inconsistencies.
- **Threshold:** both methods use the same `fedcssl.train.evaluate`, which decides by `logits.argmax` (softmax threshold 0.5; a tie goes to benign). Nothing is tuned on test data, and there is no validation-based selection: round 30 is released.
- **Ranking metrics:**
  - ROC-AUC shows no consistent improvement: +0.008 on TON-IoT (not significant), −0.002 on Bot-IoT, −0.023 on Edge-IIoTset (significant).
  - PR-AUC is lower on all three, descriptively.
  - The F1 gain is an operating-point effect. On Bot-IoT, 6 of 30 FedAvg+DP seeds have recall < 0.2 at the default threshold, against 0 warm-up seeds, but the gain is not limited to those seeds.
- **AUC safeguard:** the manuscript now says "no *significant* AUC loss, which is not evidence of non-inferiority". Table 4's rule wording was corrected to match the plan. No equivalence margin was introduced.
- **Fairness caveat (stated in the paper):** a FedAvg+DP baseline whose threshold is calibrated on validation data might shrink the F1 advantage. This was not tested, and is not required for the paper's claim, which is restricted to the default operating point.
