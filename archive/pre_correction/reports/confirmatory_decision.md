# Confirmatory test: fed_cssl_dp_w5_s1 vs fedavg_dp_s1, label fraction 0.05, seeds 100–129 (n = 30)

| Dataset | Metric | Warm-up 5 | FedAvg+DP | Δ [95% CI] | d_z | p (t) | p (Holm) | p (Wilcoxon) |
|---|---|---|---|---|---|---|---|---|
| edgeiiot | f1 | 0.5598 | 0.5497 | +0.0101 [±0.0287] | +0.13 | 0.4770 | 0.4770 | 0.4945 |
| toniot | f1 | 0.8314 | 0.7648 | +0.0666 [±0.0312] | +0.80 | 0.0002 | 0.0005 | 0.0007 |
| botiot | f1 | 0.9296 | 0.8911 | +0.0385 [±0.0421] | +0.34 | 0.0713 | 0.1426 | 0.0879 |
| edgeiiot | auc | 0.7413 | 0.7638 | -0.0224 [±0.0117] | -0.72 | 0.0005 | 0.0012 | 0.0007 |
| toniot | auc | 0.8825 | 0.8745 | +0.0080 [±0.0074] | +0.40 | 0.0354 | 0.0354 | 0.0310 |
| botiot | auc | 0.9853 | 0.9920 | -0.0067 [±0.0034] | -0.73 | 0.0004 | 0.0012 | 0.0002 |

Significant F1 gains (Holm): ['toniot']; significant AUC losses (Holm): ['botiot', 'edgeiiot'].

**Verdict: NOT CONFIRMED** (1/3 datasets with a clean F1 gain; rule needs ≥ 2).
