# Pre-declared test: public data from other machines + private federated DP
(written and committed before any run)

Date: 2026-10-27.

**Origin.** The public confirmatory test (`reports/public_confirmatory_decision.md`)
confirmed pub_sup > scratch. A descriptive public-only baseline then showed that with
*random* public pools the public model alone already matches pub_sup + DP. Only with the
TON-IoT source-IP pool did private federated DP add accuracy (public-only AUC
0.935 ± 0.042 → 0.979). This test asks whether that holds when the public data comes from
other machines on all three datasets, against both baselines.

## Hypothesis
When the public pool comes from source machines that do not appear among the private
clients' data, public supervised pretraining followed by federated DP fine-tuning beats both
(a) the public model alone and (b) federated DP from scratch, at the same end-to-end (ε, δ).

## Design
- Datasets: edgeiiot, toniot, botiot. Seeds 300–309 (never used before).
- Public pool: whole source IPs (Edge-IIoTset `ip.src_host`, TON-IoT `src_ip`, Bot-IoT
  `saddr`). Target 20% of training rows; each class's share of the pool in [10%, 30%];
  chosen per seed by `fedcssl.public.srcip_public`. The test set is unchanged (random split).
- Data facts known before running (feasibility check, no training):
  - Edge-IIoTset: pools of about 15% (the band binds). Normal traffic comes from 8 source
    addresses; the placeholder "0" (no IP, about 17% of normal rows) is treated as one group.
  - Bot-IoT: attacks come from 4 machines (about 25% each), so each pool holds one attacker machine.
  - TON-IoT: pools of about 20%.
- Private clients: the remaining rows, Dirichlet α = 0.5 over 10 clients, all labeled;
  features standardized with public statistics (same data_clean/ limitation as before).
- Privacy: ε ∈ {3, 8}, δ = 1e-5, σ calibrated per run so the worst-case client reaches ε exactly.
- Methods: public_only (supervised model trained 20 epochs on the public pool, no federation);
  scratch (FedAvg+DP); pub_sup (public model, then FedAvg+DP); fedavg (non-private, context).
- Federated settings unchanged: 30 rounds, 6/10 clients, 1 local epoch, batch 64,
  Adam 1e-3, C = 1.0, final-round release.

## Decision rule
- Family: pub_sup DP minus public_only, and pub_sup DP minus scratch DP, paired ΔAUC, for
  3 datasets × 2 ε = 12 paired t-tests, Holm across all 12.
- **Confirmed** if at ε = 3, pub_sup DP beats BOTH public_only and scratch with a significant
  positive ΔAUC (Holm p < 0.05) on at least 2 of 3 datasets.
- Descriptive only: ε = 8, F1, the gap to non-private fedavg.
