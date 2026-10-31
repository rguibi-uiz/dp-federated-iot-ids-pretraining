# Second self-supervised objective and linear probe (exploratory)

## E1: DP fine-tuning after self-supervised pretraining (20% labels, σ = 1, 10 seeds)

Paired against FedAvg+DP on the same seeds and pools; unadjusted p-values, descriptive only.

| Dataset | Variant | AUC (mean ± sd) | ΔAUC vs FedAvg+DP | p | F1 |
|---|---|---|---|---|---|
| Edge-IIoTset | FedAvg+DP (no pretraining) | 0.8669 ± 0.0110 | +0.0000 | — | 0.7569 |
| Edge-IIoTset | Contrastive, every round | 0.8475 ± 0.0110 | -0.0193 | 0.00115 | 0.7292 |
| Edge-IIoTset | Contrastive, warm-up 5 | 0.8653 ± 0.0082 | -0.0016 | 0.333 | 0.7628 |
| Edge-IIoTset | Masked reconstruction, every round | 0.8405 ± 0.0200 | -0.0263 | 0.00252 | 0.7214 |
| Edge-IIoTset | Masked reconstruction, warm-up 5 | 0.8636 ± 0.0104 | -0.0033 | 0.447 | 0.7368 |
| TON-IoT | FedAvg+DP (no pretraining) | 0.9684 ± 0.0065 | +0.0000 | — | 0.9170 |
| TON-IoT | Contrastive, every round | 0.9552 ± 0.0086 | -0.0132 | 0.000143 | 0.9224 |
| TON-IoT | Contrastive, warm-up 5 | 0.9661 ± 0.0038 | -0.0023 | 0.212 | 0.9246 |
| TON-IoT | Masked reconstruction, every round | 0.9251 ± 0.0239 | -0.0433 | 7.38e-05 | 0.8802 |
| TON-IoT | Masked reconstruction, warm-up 5 | 0.9614 ± 0.0090 | -0.0070 | 0.0154 | 0.9198 |
| Bot-IoT | FedAvg+DP (no pretraining) | 0.9878 ± 0.0019 | +0.0000 | — | 0.9501 |
| Bot-IoT | Contrastive, every round | 0.9744 ± 0.0133 | -0.0134 | 0.00742 | 0.9261 |
| Bot-IoT | Contrastive, warm-up 5 | 0.9872 ± 0.0020 | -0.0005 | 0.178 | 0.9495 |
| Bot-IoT | Masked reconstruction, every round | 0.9867 ± 0.0031 | -0.0010 | 0.245 | 0.9478 |
| Bot-IoT | Masked reconstruction, warm-up 5 | 0.9894 ± 0.0015 | +0.0017 | 0.0199 | 0.9516 |

## E2: linear probe on frozen federated encoders (non-private, 5 seeds)

| Dataset | Random encoder | Contrastive | Masked reconstruction | Supervised FedAvg |
|---|---|---|---|---|
| Edge-IIoTset | 0.8715 ± 0.0076 | 0.8971 ± 0.0053 | 0.8983 ± 0.0021 | 0.9050 ± 0.0048 |
| TON-IoT | 0.9676 ± 0.0049 | 0.9762 ± 0.0024 | 0.9798 ± 0.0027 | 0.9851 ± 0.0015 |
| Bot-IoT | 0.9909 ± 0.0019 | 0.9959 ± 0.0009 | 0.9960 ± 0.0005 | 0.9973 ± 0.0002 |
