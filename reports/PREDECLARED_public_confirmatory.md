# Pre-declared confirmatory test: public supervised pretraining + private federated DP
(written and committed before any run)

Date: 2026-10-27.

**Origin.** In the public pilot (`reports/public_pilot_decision.md`), supervised pretraining
on a labeled public pool (`pub_sup`) was a descriptive reference. It beat DP from scratch by
+0.017 to +0.027 AUC on Edge-IIoTset and TON-IoT at ε = 3 and 8. That came from exploration;
this file tests it on fresh seeds under harder conditions.

## Hypothesis
Initializing federated DP training with a model pretrained, with labels, on a small public
pool improves AUC over federated DP training from scratch, at the same end-to-end (ε, δ) for
the private clients.

## Design
- Datasets: edgeiiot, toniot, botiot. Seeds 200–209 (never used before).
- Public settings (7):
  - random 5% of training rows: all 3 datasets
  - random 20% of training rows: all 3 datasets
  - TON-IoT source-IP pool: whole source IPs, about 20% of rows, each class's share
    in [10%, 30%], so public and private traffic come from different machines
- Private clients: the rest of the training rows, Dirichlet α = 0.5 over 10 clients, all labeled.
  Features re-standardized with public statistics only (same limitation as the pilot:
  column selection and imputation in data_clean/ were fitted on the full training split).
- Privacy: ε ∈ {3, 8}, δ = 1e-5. σ is calibrated per run so the worst-case client reaches
  ε exactly (RDP); the PRV value is also reported.
- Methods: scratch (FedAvg+DP, random init); pub_sup (encoder + classifier trained 20 epochs on
  public labels, then FedAvg+DP); fedavg (non-private, from scratch, context only).
- Federated settings as in the pilot: 30 rounds, 6/10 clients, 1 local epoch, batch 64,
  Adam 1e-3, C = 1.0, final-round release.

## Decision rule
- Family: pub_sup − scratch, paired ΔAUC, for 7 settings × 2 ε = 14 paired t-tests,
  Holm across all 14.
- **Main claim confirmed** if ΔAUC > 0 is significant (Holm p < 0.05) for random 5% at ε = 3
  on at least 2 of 3 datasets.
- **Realistic claim confirmed** if the main claim holds AND the TON-IoT source-IP setting at
  ε = 3 is also a significant positive ΔAUC.
- Descriptive only (no effect on the verdict): F1, PRV ε, and the gap between pub_sup and
  non-private fedavg.
