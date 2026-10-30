# Pre-declared pilot: public pretraining + private DP fine-tuning (committed before any run)

Date: 2026-10-27.

## Question
Does pretraining the encoder on a public pool (no labels, contrastive) and then running
federated DP fine-tuning on private clients beat federated DP training from scratch at a
strong privacy level?

## Setting
- Datasets: edgeiiot, toniot (data_clean/ splits). Seeds 0–4.
- Per seed, the training set is split at random into a public pool (20%) and a private pool (80%).
  Features are re-standardized with public-pool statistics only.
  Known pilot limitation: column selection and median imputation were fitted on the full
  training split in data_clean/. The full study will refit them on public data only.
- Private pool: Dirichlet (α = 0.5) partition over 10 clients; all private records labeled.
- Privacy: σ is calibrated per run so that the worst-case client reaches the target ε exactly
  (RDP, δ = 1e-5), using the pre-generated, data-independent client-selection schedule.
  Targets: ε = 3 and ε = 8. Achieved ε is also reported with the PRV accountant.
- Federated fine-tuning: 30 rounds, 6/10 clients per round, 1 local epoch, batch 64, Adam 1e-3,
  C = 1.0, encoder and classifier both trained, final-round release (as in step 2).

## Methods
- scratch: FedAvg+DP from random initialization
- pub_cssl: encoder pretrained on the public pool with NT-Xent (20 epochs, no labels, same
  augmentations as before), classifier random; then FedAvg+DP
- pub_sup (reference): encoder + classifier trained on the public pool with labels (20 epochs);
  then FedAvg+DP
- fedavg (context only): non-private FedAvg from scratch

## Decision rule
- Primary: paired ΔAUC (pub_cssl minus scratch) at ε = 8, per dataset, paired t-test,
  Holm across the 2 datasets.
- **Pass** if ΔAUC > 0 is significant (Holm p < 0.05) on both datasets.
- Everything else (ε = 3, F1, pub_sup, fedavg) is reported descriptively and does not change the verdict.
- Pass → full study (3 datasets, 10 seeds, public pool from different machines on TON-IoT,
  stronger MIA, ε sweep). Fail → re-evaluation paper.
