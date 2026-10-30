# Public data from other machines + private federated DP (seeds 300–309, n = 10)

| Dataset | public only | scratch DP ε=3 | pub_sup DP ε=3 | scratch DP ε=8 | pub_sup DP ε=8 | non-private |
|---|---|---|---|---|---|---|
| edgeiiot | 0.6418 ± 0.0441 | 0.7124 ± 0.0127 | 0.7489 ± 0.0368 | 0.7201 ± 0.0124 | 0.7663 ± 0.0312 | 0.7967 ± 0.0310 |
| toniot | 0.9371 ± 0.0595 | 0.9658 ± 0.0067 | 0.9782 ± 0.0064 | 0.9710 ± 0.0037 | 0.9815 ± 0.0028 | 0.9805 ± 0.0158 |
| botiot | 0.9881 ± 0.0047 | 0.9896 ± 0.0023 | 0.9952 ± 0.0028 | 0.9922 ± 0.0016 | 0.9960 ± 0.0024 | 0.9982 ± 0.0003 |

(AUC, mean ± sd. F1 is in the per-run JSON files.)

## Primary family: pub_sup (DP) minus reference, ΔAUC (Holm over 12)

| Dataset | ε | Reference | ΔAUC [95% CI] | p | p (Holm) | Result |
|---|---|---|---|---|---|---|
| edgeiiot | 3 | public_only | +0.1071 [±0.0338] | 5.294e-05 | 0.0004764 | gain |
| edgeiiot | 3 | scratch | +0.0365 [±0.0308] | 0.02509 | 0.07527 | n.s. |
| edgeiiot | 8 | public_only | +0.1245 [±0.0300] | 6.053e-06 | 6.822e-05 | gain |
| edgeiiot | 8 | scratch | +0.0461 [±0.0265] | 0.003399 | 0.0136 | gain |
| toniot | 3 | public_only | +0.0411 [±0.0419] | 0.05361 | 0.08223 | n.s. |
| toniot | 3 | scratch | +0.0124 [±0.0044] | 0.0001191 | 0.0007148 | gain |
| toniot | 8 | public_only | +0.0444 [±0.0422] | 0.04111 | 0.08223 | n.s. |
| toniot | 8 | scratch | +0.0105 [±0.0025] | 5.685e-06 | 6.822e-05 | gain |
| botiot | 3 | public_only | +0.0071 [±0.0024] | 8.462e-05 | 0.0006368 | gain |
| botiot | 3 | scratch | +0.0056 [±0.0016] | 2.765e-05 | 0.0002765 | gain |
| botiot | 8 | public_only | +0.0079 [±0.0026] | 7.96e-05 | 0.0006368 | gain |
| botiot | 8 | scratch | +0.0038 [±0.0015] | 0.0002204 | 0.001102 | gain |

Datasets where pub_sup DP (ε = 3) beats BOTH public-only and scratch: ['botiot'] → **NOT CONFIRMED** (rule: ≥ 2 of 3).
