# Pre-declared confirmatory test (written and committed before any run)

Date: 2026-10-27.

**Origin.** In the follow-up (`reports/followup_decision.md`), contrastive warm-up at label
fraction 0.05 showed large F1 gains over FedAvg+DP on all three datasets. None survived Holm
correction. The signal came from exploration, so it is tested here on fresh, independent seeds.

## Hypothesis
At label fraction 0.05, Fed-CSSL-DP with contrastive warm-up of 5 rounds (`fed_cssl_dp_w5`)
achieves a higher binary F1 than FedAvg+DP, at an identical DP configuration.

Why w5 and not w10: w5 had the larger mean F1 gain across the three datasets in the follow-up
(+0.086 vs +0.080). Only one variant is tested, to keep power and avoid a second family.

## Design
- Datasets: edgeiiot, toniot, botiot (data_clean/ splits, unchanged)
- Seeds: 100–129 (30 seeds, none used before). The seed sets the partition, the labeled/unlabeled
  split and the training randomness.
- Methods: fedavg_dp, fed_cssl_dp with warm-up 5; σ = 1.0; all else as in step 2
- Release: final round (30)

## Decision rule
- Primary: paired ΔF1 (w5 minus FedAvg+DP) per dataset, two-sided paired t-test, Holm across
  the 3 datasets.
- Secondary (safety): paired ΔAUC per dataset, two-sided paired t-test, Holm across the 3 datasets.
- **Confirmed** if ΔF1 > 0 is significant (Holm p < 0.05) in at least 2 of 3 datasets AND
  there is no significant AUC loss on those datasets.
- Otherwise **not confirmed**: the follow-up signal is treated as noise and the work is
  written up as a negative / characterization study.
- Wilcoxon p-values, 95% CIs and d_z are reported alongside, but the decision uses the rule above.
