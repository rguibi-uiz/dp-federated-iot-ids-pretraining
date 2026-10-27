# Pre-declared follow-up (written and committed before any run)

Date: 2026-10-27. Context: at label fraction 0.2, Fed-CSSL-DP did not beat FedAvg+DP
(`reports/summary_lf0.2.md`). This follow-up tests two questions, with the full grid
fixed in advance. Nothing is added or dropped after the results are seen.

## Q1: Does contrastive pretraining help when labels are scarcer?
- Label fractions: 0.05, 0.1 (each client: disjoint labeled / unlabeled pools)
- Methods: fedavg, fed_cssl, fedavg_dp, fed_cssl_dp
- σ = 1.0, all other hyperparameters as in step 2

## Q2: Does pretraining only in early rounds help (warm-up schedule)?
- fed_cssl_dp with contrastive pretraining in rounds 1..R_w only (R_w ∈ {5, 10}); after that,
  DP fine-tuning only. The encoder stays trainable and is still shared every round
  (not frozen; this is not the phase-separated design of the EPJ paper).
- Label fractions: 0.05, 0.1, 0.2

## Common settings
- Datasets: edgeiiot, toniot, botiot
- Seeds 0–9, final-round release, same data_clean/ splits

## Decision rule
- Comparison: each Fed-CSSL-DP variant minus FedAvg+DP at the same label fraction, paired by seed.
- Family: all such comparisons in this file (3 datasets × [2 label fractions for Q1 +
  6 variant-fraction pairs for Q2] × 2 metrics). Holm correction across the family.
- "Real gain" if, for one variant at one label fraction, ΔF1 or ΔAUC is positive and
  significant after Holm in at least 2 of 3 datasets, with no significant loss on the other
  metric on those datasets.
- If no variant meets this, the conclusion is that contrastive pretraining does not
  improve DP federated intrusion detection in this setup, and the paper is written as a
  negative / characterization study (or this line of work is stopped).
