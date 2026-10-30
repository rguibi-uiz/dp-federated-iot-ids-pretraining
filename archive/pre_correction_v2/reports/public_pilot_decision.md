# Public-pretraining pilot (5 seeds)

| Dataset | Method | F1 mean ± sd | AUC mean ± sd | ε worst RDP / PRV |
|---|---|---|---|---|
| edgeiiot | scratch_eps3 | 0.7675 ± 0.0135 | 0.8856 ± 0.0037 | 3.00 / 2.75 (σ≈2.93) |
| edgeiiot | pub_cssl_eps3 | 0.7765 ± 0.0058 | 0.8907 ± 0.0070 | 3.00 / 2.75 (σ≈2.93) |
| edgeiiot | pub_sup_eps3 | 0.7987 ± 0.0096 | 0.9129 ± 0.0007 | 3.00 / 2.75 (σ≈2.93) |
| edgeiiot | scratch_eps8 | 0.7747 ± 0.0079 | 0.8962 ± 0.0012 | 8.00 / 7.30 (σ≈1.43) |
| edgeiiot | pub_cssl_eps8 | 0.7807 ± 0.0099 | 0.8988 ± 0.0047 | 8.00 / 7.30 (σ≈1.43) |
| edgeiiot | pub_sup_eps8 | 0.7973 ± 0.0103 | 0.9143 ± 0.0005 | 8.00 / 7.30 (σ≈1.43) |
| edgeiiot | fedavg | 0.8056 ± 0.0082 | 0.9162 ± 0.0015 | — |
| toniot | scratch_eps3 | 0.9380 ± 0.0112 | 0.9707 ± 0.0010 | 3.00 / 2.75 (σ≈2.63) |
| toniot | pub_cssl_eps3 | 0.9463 ± 0.0026 | 0.9688 ± 0.0033 | 3.00 / 2.75 (σ≈2.63) |
| toniot | pub_sup_eps3 | 0.9713 ± 0.0037 | 0.9916 ± 0.0007 | 3.00 / 2.75 (σ≈2.63) |
| toniot | scratch_eps8 | 0.9525 ± 0.0048 | 0.9753 ± 0.0023 | 8.00 / 7.28 (σ≈1.31) |
| toniot | pub_cssl_eps8 | 0.9568 ± 0.0052 | 0.9733 ± 0.0039 | 8.00 / 7.28 (σ≈1.31) |
| toniot | pub_sup_eps8 | 0.9730 ± 0.0026 | 0.9917 ± 0.0005 | 8.00 / 7.28 (σ≈1.31) |
| toniot | fedavg | 0.9674 ± 0.0105 | 0.9904 ± 0.0013 | — |

## Paired differences vs scratch (descriptive except the primary row)

| Dataset | ε | Comparison | ΔF1 (p) | ΔAUC (p) |
|---|---|---|---|---|
| edgeiiot | 3 | pub_cssl − scratch | +0.0090 (0.3169) | +0.0051 (0.1873) |
| edgeiiot | 3 | pub_sup − scratch | +0.0312 (0.0139) | +0.0273 (0.0001) |
| edgeiiot | 8 | pub_cssl − scratch | +0.0060 (0.0550) | +0.0026 (0.2931) |
| edgeiiot | 8 | pub_sup − scratch | +0.0226 (0.0036) | +0.0180 (0.0000) |
| toniot | 3 | pub_cssl − scratch | +0.0083 (0.1777) | -0.0019 (0.3102) |
| toniot | 3 | pub_sup − scratch | +0.0333 (0.0053) | +0.0209 (0.0000) |
| toniot | 8 | pub_cssl − scratch | +0.0043 (0.1465) | -0.0020 (0.4838) |
| toniot | 8 | pub_sup − scratch | +0.0205 (0.0019) | +0.0165 (0.0001) |

## Primary test: pub_cssl − scratch, AUC, ε = 8 (Holm over 2 datasets)

| Dataset | ΔAUC | p | p (Holm) |
|---|---|---|---|
| edgeiiot | +0.0026 | 0.2931 | 0.5862 |
| toniot | -0.0020 | 0.4838 | 0.5862 |

**Verdict: FAIL** (rule: significant positive ΔAUC on both datasets).
