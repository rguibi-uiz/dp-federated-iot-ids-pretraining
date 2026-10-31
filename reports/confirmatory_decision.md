# Confirmatory test: fed_cssl_dp_w5_s1 vs fedavg_dp_s1, label fraction 0.05, seeds 100–129 (n = 30)

| Dataset | Metric | Warm-up 5 | FedAvg+DP | Δ [95% CI] | d_z | p (t) | p (Holm) | p (Wilcoxon) |
|---|---|---|---|---|---|---|---|---|
| edgeiiot | f1 | 0.5616 | 0.5497 | +0.0120 [±0.0322] | +0.14 | 0.4529 | 0.4529 | 0.4945 |
| toniot | f1 | 0.8356 | 0.7651 | +0.0705 [±0.0330] | +0.80 | 0.0001 | 0.0004 | 0.0015 |
| botiot | f1 | 0.8589 | 0.6970 | +0.1619 [±0.0774] | +0.78 | 0.0002 | 0.0004 | 0.0000 |
| edgeiiot | auc | 0.7406 | 0.7638 | -0.0232 [±0.0118] | -0.73 | 0.0004 | 0.0012 | 0.0008 |
| toniot | auc | 0.8824 | 0.8744 | +0.0080 [±0.0080] | +0.37 | 0.0519 | 0.1039 | 0.0606 |
| botiot | auc | 0.9669 | 0.9685 | -0.0016 [±0.0059] | -0.10 | 0.5861 | 0.5861 | 0.4045 |

Significant F1 gains (Holm): ['toniot', 'botiot']; significant AUC losses (Holm): ['edgeiiot'].

**Verdict: CONFIRMED** (2/3 datasets with a clean F1 gain; rule needs ≥ 2).
