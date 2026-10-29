# Public data from other machines + private federated DP (seeds 300–309, n = 10)

| Dataset | public only | scratch DP ε=3 | pub_sup DP ε=3 | scratch DP ε=8 | pub_sup DP ε=8 | non-private |
|---|---|---|---|---|---|---|
| edgeiiot | 0.6418 ± 0.0441 | 0.7124 ± 0.0127 | 0.7489 ± 0.0368 | 0.7201 ± 0.0124 | 0.7663 ± 0.0312 | 0.7967 ± 0.0310 |
| toniot | 0.9371 ± 0.0595 | 0.9658 ± 0.0067 | 0.9782 ± 0.0064 | 0.9710 ± 0.0037 | 0.9815 ± 0.0028 | 0.9805 ± 0.0158 |
| botiot | 0.9994 ± 0.0007 | 0.9986 ± 0.0005 | 0.9996 ± 0.0005 | 0.9987 ± 0.0003 | 0.9997 ± 0.0004 | 0.9991 ± 0.0004 |

(AUC, mean ± sd. F1 is in the per-run JSON files.)

## Primary family: pub_sup (DP) minus reference, ΔAUC (Holm over 12)

| Dataset | ε | Reference | ΔAUC [95% CI] | p | p (Holm) | Result |
|---|---|---|---|---|---|---|
| edgeiiot | 3 | public_only | +0.1071 [±0.0338] | 5.294e-05 | 0.0004764 | gain |
| edgeiiot | 3 | scratch | +0.0365 [±0.0308] | 0.02509 | 0.1255 | n.s. |
| edgeiiot | 8 | public_only | +0.1245 [±0.0300] | 6.053e-06 | 6.822e-05 | gain |
| edgeiiot | 8 | scratch | +0.0461 [±0.0265] | 0.003399 | 0.02039 | gain |
| toniot | 3 | public_only | +0.0411 [±0.0419] | 0.05361 | 0.1645 | n.s. |
| toniot | 3 | scratch | +0.0124 [±0.0044] | 0.0001191 | 0.0009531 | gain |
| toniot | 8 | public_only | +0.0444 [±0.0422] | 0.04111 | 0.1645 | n.s. |
| toniot | 8 | scratch | +0.0105 [±0.0025] | 5.685e-06 | 6.822e-05 | gain |
| botiot | 3 | public_only | +0.0002 [±0.0003] | 0.1352 | 0.1773 | n.s. |
| botiot | 3 | scratch | +0.0010 [±0.0004] | 0.0002434 | 0.001704 | gain |
| botiot | 8 | public_only | +0.0002 [±0.0003] | 0.08865 | 0.1773 | n.s. |
| botiot | 8 | scratch | +0.0009 [±0.0003] | 3.366e-05 | 0.0003366 | gain |

Datasets where pub_sup DP (ε = 3) beats BOTH public-only and scratch: none → **NOT CONFIRMED** (rule: ≥ 2 of 3).
