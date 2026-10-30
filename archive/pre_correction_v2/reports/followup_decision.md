# Follow-up decision (pre-declared rule, Holm over 48 paired comparisons vs fedavg_dp_s1)

| Variant | Label frac | Dataset | Metric | Variant | FedAvg+DP | Δ | p | p (Holm) | Result |
|---|---|---|---|---|---|---|---|---|---|
| fed_cssl_dp_s1 | 0.05 | edgeiiot | f1 | 0.5184 | 0.4754 | +0.0431 | 0.4827 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | edgeiiot | auc | 0.7048 | 0.7796 | -0.0748 | 0.0003 | 0.0162 | loss |
| fed_cssl_dp_s1 | 0.05 | toniot | f1 | 0.8261 | 0.7781 | +0.0480 | 0.0784 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | toniot | auc | 0.8990 | 0.8823 | +0.0167 | 0.1396 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | botiot | f1 | 0.8123 | 0.7508 | +0.0615 | 0.2338 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | botiot | auc | 0.9245 | 0.9652 | -0.0407 | 0.0005 | 0.0226 | loss |
| fed_cssl_dp_s1 | 0.1 | edgeiiot | f1 | 0.5855 | 0.6744 | -0.0889 | 0.0429 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.1 | edgeiiot | auc | 0.7863 | 0.8119 | -0.0256 | 0.0122 | 0.4496 | n.s. |
| fed_cssl_dp_s1 | 0.1 | toniot | f1 | 0.8786 | 0.8914 | -0.0128 | 0.3952 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.1 | toniot | auc | 0.9330 | 0.9114 | +0.0217 | 0.0018 | 0.0779 | n.s. |
| fed_cssl_dp_s1 | 0.1 | botiot | f1 | 0.8663 | 0.9079 | -0.0416 | 0.0004 | 0.0165 | loss |
| fed_cssl_dp_s1 | 0.1 | botiot | auc | 0.9455 | 0.9786 | -0.0331 | 0.0005 | 0.0226 | loss |
| fed_cssl_dp_w5_s1 | 0.05 | edgeiiot | f1 | 0.5829 | 0.4754 | +0.1076 | 0.0611 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | edgeiiot | auc | 0.7601 | 0.7796 | -0.0195 | 0.1233 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | toniot | f1 | 0.8567 | 0.7781 | +0.0786 | 0.0087 | 0.3308 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | toniot | auc | 0.9098 | 0.8823 | +0.0275 | 0.0262 | 0.8648 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | botiot | f1 | 0.8554 | 0.7508 | +0.1046 | 0.0201 | 0.7048 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | botiot | auc | 0.9561 | 0.9652 | -0.0091 | 0.0445 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | edgeiiot | f1 | 0.6625 | 0.6744 | -0.0119 | 0.2004 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | edgeiiot | auc | 0.8047 | 0.8119 | -0.0072 | 0.3488 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | toniot | f1 | 0.9093 | 0.8914 | +0.0179 | 0.1343 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | toniot | auc | 0.9361 | 0.9114 | +0.0248 | 0.0066 | 0.2641 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | botiot | f1 | 0.9140 | 0.9079 | +0.0061 | 0.5326 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | botiot | auc | 0.9756 | 0.9786 | -0.0029 | 0.2492 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | edgeiiot | f1 | 0.7620 | 0.7572 | +0.0048 | 0.5349 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | edgeiiot | auc | 0.8652 | 0.8669 | -0.0017 | 0.3025 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | toniot | f1 | 0.9258 | 0.9178 | +0.0081 | 0.0553 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | toniot | auc | 0.9642 | 0.9683 | -0.0041 | 0.0081 | 0.3143 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | botiot | f1 | 0.9495 | 0.9501 | -0.0006 | 0.7845 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | botiot | auc | 0.9872 | 0.9878 | -0.0006 | 0.1611 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | edgeiiot | f1 | 0.5638 | 0.4754 | +0.0885 | 0.1065 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | edgeiiot | auc | 0.7642 | 0.7796 | -0.0155 | 0.3071 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | toniot | f1 | 0.8706 | 0.7781 | +0.0926 | 0.0023 | 0.0994 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | toniot | auc | 0.9200 | 0.8823 | +0.0377 | 0.0034 | 0.1424 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | botiot | f1 | 0.8557 | 0.7508 | +0.1049 | 0.0251 | 0.8538 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | botiot | auc | 0.9508 | 0.9652 | -0.0144 | 0.0176 | 0.6333 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | edgeiiot | f1 | 0.6609 | 0.6744 | -0.0135 | 0.1754 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | edgeiiot | auc | 0.8123 | 0.8119 | +0.0004 | 0.9506 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | toniot | f1 | 0.9091 | 0.8914 | +0.0177 | 0.1399 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | toniot | auc | 0.9367 | 0.9114 | +0.0254 | 0.0039 | 0.1612 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | botiot | f1 | 0.9104 | 0.9079 | +0.0024 | 0.8042 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | botiot | auc | 0.9699 | 0.9786 | -0.0087 | 0.0355 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | edgeiiot | f1 | 0.7636 | 0.7572 | +0.0064 | 0.3459 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | edgeiiot | auc | 0.8672 | 0.8669 | +0.0004 | 0.8733 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | toniot | f1 | 0.9252 | 0.9178 | +0.0074 | 0.0402 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | toniot | auc | 0.9662 | 0.9683 | -0.0020 | 0.3292 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | botiot | f1 | 0.9482 | 0.9501 | -0.0019 | 0.4313 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | botiot | auc | 0.9865 | 0.9878 | -0.0013 | 0.0752 | 1.0000 | n.s. |

## Rule check (real gain needs ≥ 2 of 3 datasets)

| Variant | Label frac | Datasets with a clean gain |
|---|---|---|
| fed_cssl_dp_s1 | 0.05 | 0/3 |
| fed_cssl_dp_s1 | 0.1 | 0/3 |
| fed_cssl_dp_w5_s1 | 0.05 | 0/3 |
| fed_cssl_dp_w5_s1 | 0.1 | 0/3 |
| fed_cssl_dp_w5_s1 | 0.2 | 0/3 |
| fed_cssl_dp_w10_s1 | 0.05 | 0/3 |
| fed_cssl_dp_w10_s1 | 0.1 | 0/3 |
| fed_cssl_dp_w10_s1 | 0.2 | 0/3 |

**Verdict:** no variant meets the rule: no real gain from contrastive pretraining.
