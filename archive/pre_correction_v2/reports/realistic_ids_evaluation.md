# Operational metrics (corrected runs, ε = 3, mean over 10 seeds)

Threshold fixed at 0.5 (argmax), chosen without test data. TPR@1%FPR: highest true-positive rate with false-positive rate ≤ 1% (threshold-free). Prevalence rows subsample attacks in the test set to the stated share (50 repetitions per seed); recall is unchanged by construction.

| Setting | Method | ROC-AUC | PR-AUC | TPR@1%FPR | FPR | Recall | Precision (50%) | Precision (10%) | Precision (1%) | F1 (1%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Edge-IIoTset, random 5% | DP scratch | 0.8858 | 0.9020 | 0.454 | 0.1853 | 0.732 | 0.839 | 0.426 | 0.069 | 0.123 |
| Edge-IIoTset, random 5% | Public + DP | 0.9083 | 0.9227 | 0.616 | 0.1184 | 0.723 | 0.878 | 0.481 | 0.083 | 0.146 |
| Edge-IIoTset, random 5% | Public only | 0.9087 | 0.9227 | 0.616 | 0.1421 | 0.751 | 0.849 | 0.413 | 0.069 | 0.121 |
| Edge-IIoTset, random 5% | Non-private | 0.9138 | 0.9268 | 0.624 | 0.2842 | 0.838 | 0.783 | 0.386 | 0.155 | 0.171 |
| TON-IoT, random 5% | DP scratch | 0.9719 | 0.9490 | 0.354 | 0.0452 | 0.933 | 0.957 | 0.699 | 0.178 | 0.297 |
| TON-IoT, random 5% | Public + DP | 0.9873 | 0.9802 | 0.667 | 0.0510 | 0.980 | 0.953 | 0.681 | 0.164 | 0.281 |
| TON-IoT, random 5% | Public only | 0.9873 | 0.9808 | 0.680 | 0.0466 | 0.980 | 0.957 | 0.701 | 0.177 | 0.300 |
| TON-IoT, random 5% | Non-private | 0.9909 | 0.9865 | 0.766 | 0.0472 | 0.938 | 0.957 | 0.705 | 0.199 | 0.303 |
| Bot-IoT, random 5% | DP scratch | 0.9901 | 0.9904 | 0.837 | 0.0620 | 0.970 | 0.940 | 0.636 | 0.136 | 0.238 |
| Bot-IoT, random 5% | Public + DP | 0.9966 | 0.9970 | 0.966 | 0.0239 | 0.986 | 0.976 | 0.821 | 0.294 | 0.452 |
| Bot-IoT, random 5% | Public only | 0.9962 | 0.9963 | 0.965 | 0.0163 | 0.980 | 0.984 | 0.875 | 0.419 | 0.574 |
| Bot-IoT, random 5% | Non-private | 0.9980 | 0.9982 | 0.987 | 0.0088 | 0.958 | 0.991 | 0.928 | 0.572 | 0.695 |
| Edge-IIoTset, random 20% | DP scratch | 0.8811 | 0.8977 | 0.448 | 0.2261 | 0.729 | 0.827 | 0.440 | 0.083 | 0.136 |
| Edge-IIoTset, random 20% | Public + DP | 0.9076 | 0.9225 | 0.618 | 0.1462 | 0.748 | 0.856 | 0.443 | 0.075 | 0.133 |
| Edge-IIoTset, random 20% | Public only | 0.9172 | 0.9294 | 0.625 | 0.1127 | 0.747 | 0.871 | 0.435 | 0.066 | 0.121 |
| Edge-IIoTset, random 20% | Non-private | 0.9140 | 0.9269 | 0.621 | 0.2171 | 0.770 | 0.838 | 0.527 | 0.311 | 0.270 |
| TON-IoT, random 20% | DP scratch | 0.9722 | 0.9498 | 0.397 | 0.0445 | 0.919 | 0.957 | 0.699 | 0.177 | 0.296 |
| TON-IoT, random 20% | Public + DP | 0.9913 | 0.9884 | 0.823 | 0.0498 | 0.991 | 0.955 | 0.689 | 0.169 | 0.288 |
| TON-IoT, random 20% | Public only | 0.9918 | 0.9888 | 0.832 | 0.0488 | 0.993 | 0.956 | 0.694 | 0.172 | 0.294 |
| TON-IoT, random 20% | Non-private | 0.9905 | 0.9865 | 0.746 | 0.0492 | 0.983 | 0.955 | 0.691 | 0.171 | 0.291 |
| Bot-IoT, random 20% | DP scratch | 0.9900 | 0.9900 | 0.841 | 0.0582 | 0.962 | 0.943 | 0.653 | 0.148 | 0.255 |
| Bot-IoT, random 20% | Public + DP | 0.9979 | 0.9983 | 0.987 | 0.0139 | 0.988 | 0.986 | 0.890 | 0.442 | 0.603 |
| Bot-IoT, random 20% | Public only | 0.9979 | 0.9983 | 0.987 | 0.0146 | 0.986 | 0.985 | 0.885 | 0.435 | 0.593 |
| Bot-IoT, random 20% | Non-private | 0.9980 | 0.9983 | 0.982 | 0.0242 | 0.978 | 0.978 | 0.875 | 0.512 | 0.645 |
| TON-IoT, other machines | DP scratch | 0.9659 | 0.9428 | 0.300 | 0.0793 | 0.906 | 0.926 | 0.591 | 0.131 | 0.224 |
| TON-IoT, other machines | Public + DP | 0.9771 | 0.9620 | 0.385 | 0.0712 | 0.972 | 0.936 | 0.613 | 0.132 | 0.231 |
| TON-IoT, other machines | Public only | 0.9373 | 0.9177 | 0.223 | 0.1166 | 0.831 | 0.895 | 0.526 | 0.106 | 0.183 |
| TON-IoT, other machines | Non-private | 0.9852 | 0.9794 | 0.634 | 0.0851 | 0.973 | 0.925 | 0.586 | 0.126 | 0.220 |
| Edge-IIoTset, other machines (300–309) | DP scratch | 0.7124 | 0.7579 | 0.272 | 0.6019 | 0.770 | 0.630 | 0.204 | 0.027 | 0.047 |
| Edge-IIoTset, other machines (300–309) | Public + DP | 0.7489 | 0.7807 | 0.296 | 0.5263 | 0.767 | 0.643 | 0.191 | 0.023 | 0.043 |
| Edge-IIoTset, other machines (300–309) | Public only | 0.6418 | 0.6958 | 0.164 | 0.1890 | 0.376 | 0.666 | 0.183 | 0.020 | 0.037 |
| Edge-IIoTset, other machines (300–309) | Non-private | 0.7967 | 0.7851 | 0.110 | 0.3745 | 0.745 | 0.711 | 0.238 | 0.029 | 0.055 |
| TON-IoT, other machines (300–309) | DP scratch | 0.9658 | 0.9394 | 0.284 | 0.0712 | 0.908 | 0.933 | 0.616 | 0.141 | 0.239 |
| TON-IoT, other machines (300–309) | Public + DP | 0.9782 | 0.9601 | 0.378 | 0.0686 | 0.978 | 0.938 | 0.623 | 0.136 | 0.237 |
| TON-IoT, other machines (300–309) | Public only | 0.9371 | 0.9011 | 0.191 | 0.1133 | 0.896 | 0.892 | 0.514 | 0.102 | 0.178 |
| TON-IoT, other machines (300–309) | Non-private | 0.9805 | 0.9716 | 0.571 | 0.0682 | 0.962 | 0.939 | 0.642 | 0.163 | 0.269 |
| Bot-IoT, other machines (300–309) | DP scratch | 0.9896 | 0.9896 | 0.832 | 0.0564 | 0.964 | 0.945 | 0.661 | 0.155 | 0.265 |
| Bot-IoT, other machines (300–309) | Public + DP | 0.9952 | 0.9942 | 0.803 | 0.0240 | 0.975 | 0.976 | 0.825 | 0.322 | 0.475 |
| Bot-IoT, other machines (300–309) | Public only | 0.9881 | 0.9841 | 0.524 | 0.0690 | 0.988 | 0.935 | 0.622 | 0.134 | 0.234 |
| Bot-IoT, other machines (300–309) | Non-private | 0.9982 | 0.9985 | 0.988 | 0.0126 | 0.979 | 0.987 | 0.901 | 0.496 | 0.641 |
