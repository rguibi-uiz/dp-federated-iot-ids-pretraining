# Second self-supervised objective and linear probe (exploratory)

## E1: DP fine-tuning after self-supervised pretraining (20% labels, σ = 1, 10 seeds)

Paired against FedAvg+DP on the same seeds and pools; unadjusted p-values, descriptive only.

| Dataset | Variant | AUC (mean ± sd) | ΔAUC vs FedAvg+DP | p | F1 |
|---|---|---|---|---|---|
| Edge-IIoTset | FedAvg+DP (no pretraining) | 0.8669 ± 0.0110 | +0.0000 | — | 0.7572 |
| Edge-IIoTset | Contrastive, every round | 0.8475 ± 0.0152 | -0.0193 | 0.00693 | 0.7332 |
| Edge-IIoTset | Contrastive, warm-up 5 | 0.8652 ± 0.0078 | -0.0017 | 0.302 | 0.7620 |
| Edge-IIoTset | Masked reconstruction, every round | 0.8401 ± 0.0192 | -0.0268 | 0.00162 | 0.7222 |
| Edge-IIoTset | Masked reconstruction, warm-up 5 | 0.8634 ± 0.0103 | -0.0035 | 0.411 | 0.7372 |
| TON-IoT | FedAvg+DP (no pretraining) | 0.9683 ± 0.0068 | +0.0000 | — | 0.9178 |
| TON-IoT | Contrastive, every round | 0.9537 ± 0.0080 | -0.0146 | 0.000562 | 0.9245 |
| TON-IoT | Contrastive, warm-up 5 | 0.9642 ± 0.0060 | -0.0041 | 0.00806 | 0.9258 |
| TON-IoT | Masked reconstruction, every round | 0.9274 ± 0.0232 | -0.0409 | 9.8e-05 | 0.8820 |
| TON-IoT | Masked reconstruction, warm-up 5 | 0.9602 ± 0.0092 | -0.0080 | 0.00227 | 0.9211 |
| Bot-IoT | FedAvg+DP (no pretraining) | 0.9878 ± 0.0020 | +0.0000 | — | 0.9501 |
| Bot-IoT | Contrastive, every round | 0.9761 ± 0.0137 | -0.0117 | 0.018 | 0.9267 |
| Bot-IoT | Contrastive, warm-up 5 | 0.9872 ± 0.0020 | -0.0006 | 0.161 | 0.9495 |
| Bot-IoT | Masked reconstruction, every round | 0.9867 ± 0.0029 | -0.0011 | 0.213 | 0.9475 |
| Bot-IoT | Masked reconstruction, warm-up 5 | 0.9894 ± 0.0014 | +0.0016 | 0.0235 | 0.9516 |

## E2: linear probe on frozen federated encoders (non-private, 5 seeds)

| Dataset | Random encoder | Contrastive | Masked reconstruction | Supervised FedAvg |
|---|---|---|---|---|
| Edge-IIoTset | 0.8715 ± 0.0074 | 0.8961 ± 0.0063 | 0.8979 ± 0.0038 | 0.9052 ± 0.0049 |
| TON-IoT | 0.9672 ± 0.0054 | 0.9767 ± 0.0021 | 0.9808 ± 0.0017 | 0.9852 ± 0.0017 |
| Bot-IoT | 0.9908 ± 0.0020 | 0.9955 ± 0.0012 | 0.9960 ± 0.0006 | 0.9973 ± 0.0001 |
