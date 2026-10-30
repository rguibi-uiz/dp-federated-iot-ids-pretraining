# Public data from other machines + private federated DP (seeds 300–309, n = 10)

| Dataset | public only | scratch DP ε=3 | pub_sup DP ε=3 | scratch DP ε=8 | pub_sup DP ε=8 | non-private |
|---|---|---|---|---|---|---|
| edgeiiot | 0.6008 ± 0.0383 | 0.7372 ± 0.0236 | 0.7585 ± 0.0625 | 0.7494 ± 0.0157 | 0.7747 ± 0.0273 | 0.7925 ± 0.0111 |
| toniot | 0.9398 ± 0.0561 | 0.9636 ± 0.0087 | 0.9794 ± 0.0046 | 0.9708 ± 0.0025 | 0.9825 ± 0.0032 | 0.9853 ± 0.0038 |
| botiot | 0.9884 ± 0.0048 | 0.9896 ± 0.0023 | 0.9953 ± 0.0027 | 0.9922 ± 0.0016 | 0.9960 ± 0.0024 | 0.9982 ± 0.0004 |

(AUC, mean ± sd. F1 is in the per-run JSON files.)

## Primary family: pub_sup (DP) minus reference, ΔAUC (Holm over 12)

| Dataset | ε | Reference | ΔAUC [95% CI] | p | p (Holm) | Result |
|---|---|---|---|---|---|---|
| edgeiiot | 3 | public_only | +0.1577 [±0.0545] | 0.0001063 | 0.0008962 | gain |
| edgeiiot | 3 | scratch | +0.0213 [±0.0451] | 0.3137 | 0.3137 | n.s. |
| edgeiiot | 8 | public_only | +0.1739 [±0.0357] | 1.601e-06 | 1.761e-05 | gain |
| edgeiiot | 8 | scratch | +0.0253 [±0.0227] | 0.03244 | 0.1297 | n.s. |
| toniot | 3 | public_only | +0.0397 [±0.0396] | 0.04987 | 0.1297 | n.s. |
| toniot | 3 | scratch | +0.0158 [±0.0070] | 0.0006513 | 0.003256 | gain |
| toniot | 8 | public_only | +0.0427 [±0.0399] | 0.03831 | 0.1297 | n.s. |
| toniot | 8 | scratch | +0.0117 [±0.0020] | 4.21e-07 | 5.052e-06 | gain |
| botiot | 3 | public_only | +0.0070 [±0.0024] | 9.957e-05 | 0.0008962 | gain |
| botiot | 3 | scratch | +0.0057 [±0.0016] | 1.649e-05 | 0.0001649 | gain |
| botiot | 8 | public_only | +0.0077 [±0.0026] | 0.0001037 | 0.0008962 | gain |
| botiot | 8 | scratch | +0.0039 [±0.0014] | 0.0001882 | 0.001129 | gain |

Datasets where pub_sup DP (ε = 3) beats BOTH public-only and scratch: ['botiot'] → **NOT CONFIRMED** (rule: ≥ 2 of 3).
