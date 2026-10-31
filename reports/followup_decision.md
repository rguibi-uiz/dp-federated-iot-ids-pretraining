# Follow-up decision (pre-declared rule, Holm over 48 paired comparisons vs fedavg_dp_s1)

| Variant | Label frac | Dataset | Metric | Variant | FedAvg+DP | Δ | p | p (Holm) | Result |
|---|---|---|---|---|---|---|---|---|---|
| fed_cssl_dp_s1 | 0.05 | edgeiiot | f1 | 0.5127 | 0.4755 | +0.0372 | 0.5430 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | edgeiiot | auc | 0.7112 | 0.7796 | -0.0684 | 0.0004 | 0.0178 | loss |
| fed_cssl_dp_s1 | 0.05 | toniot | f1 | 0.8152 | 0.7781 | +0.0371 | 0.2123 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | toniot | auc | 0.8918 | 0.8823 | +0.0095 | 0.4237 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | botiot | f1 | 0.8053 | 0.7507 | +0.0546 | 0.2099 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.05 | botiot | auc | 0.9275 | 0.9651 | -0.0376 | 0.0016 | 0.0709 | n.s. |
| fed_cssl_dp_s1 | 0.1 | edgeiiot | f1 | 0.5917 | 0.6742 | -0.0825 | 0.0436 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.1 | edgeiiot | auc | 0.7843 | 0.8119 | -0.0276 | 0.0375 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.1 | toniot | f1 | 0.8794 | 0.8973 | -0.0179 | 0.2334 | 1.0000 | n.s. |
| fed_cssl_dp_s1 | 0.1 | toniot | auc | 0.9328 | 0.9110 | +0.0218 | 0.0013 | 0.0582 | n.s. |
| fed_cssl_dp_s1 | 0.1 | botiot | f1 | 0.8558 | 0.9077 | -0.0520 | 0.0004 | 0.0191 | loss |
| fed_cssl_dp_s1 | 0.1 | botiot | auc | 0.9411 | 0.9785 | -0.0374 | 0.0015 | 0.0660 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | edgeiiot | f1 | 0.5983 | 0.4755 | +0.1228 | 0.0563 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | edgeiiot | auc | 0.7620 | 0.7796 | -0.0176 | 0.1437 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | toniot | f1 | 0.8489 | 0.7781 | +0.0708 | 0.0182 | 0.6922 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | toniot | auc | 0.9076 | 0.8823 | +0.0254 | 0.0325 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | botiot | f1 | 0.8555 | 0.7507 | +0.1048 | 0.0242 | 0.8947 | n.s. |
| fed_cssl_dp_w5_s1 | 0.05 | botiot | auc | 0.9552 | 0.9651 | -0.0099 | 0.0291 | 0.9902 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | edgeiiot | f1 | 0.6599 | 0.6742 | -0.0144 | 0.1207 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | edgeiiot | auc | 0.8062 | 0.8119 | -0.0057 | 0.4625 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | toniot | f1 | 0.9093 | 0.8973 | +0.0120 | 0.2823 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | toniot | auc | 0.9349 | 0.9110 | +0.0239 | 0.0092 | 0.3677 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | botiot | f1 | 0.9141 | 0.9077 | +0.0063 | 0.5216 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.1 | botiot | auc | 0.9752 | 0.9785 | -0.0034 | 0.2183 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | edgeiiot | f1 | 0.7628 | 0.7569 | +0.0059 | 0.4409 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | edgeiiot | auc | 0.8653 | 0.8669 | -0.0016 | 0.3327 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | toniot | f1 | 0.9246 | 0.9170 | +0.0076 | 0.0346 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | toniot | auc | 0.9661 | 0.9684 | -0.0023 | 0.2121 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | botiot | f1 | 0.9495 | 0.9501 | -0.0006 | 0.7862 | 1.0000 | n.s. |
| fed_cssl_dp_w5_s1 | 0.2 | botiot | auc | 0.9872 | 0.9878 | -0.0005 | 0.1780 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | edgeiiot | f1 | 0.5682 | 0.4755 | +0.0927 | 0.1294 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | edgeiiot | auc | 0.7605 | 0.7796 | -0.0190 | 0.2189 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | toniot | f1 | 0.8641 | 0.7781 | +0.0860 | 0.0038 | 0.1568 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | toniot | auc | 0.9204 | 0.8823 | +0.0382 | 0.0027 | 0.1147 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | botiot | f1 | 0.8508 | 0.7507 | +0.1002 | 0.0242 | 0.8947 | n.s. |
| fed_cssl_dp_w10_s1 | 0.05 | botiot | auc | 0.9485 | 0.9651 | -0.0166 | 0.0093 | 0.3677 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | edgeiiot | f1 | 0.6603 | 0.6742 | -0.0139 | 0.1649 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | edgeiiot | auc | 0.8135 | 0.8119 | +0.0017 | 0.7843 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | toniot | f1 | 0.9098 | 0.8973 | +0.0125 | 0.2617 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | toniot | auc | 0.9363 | 0.9110 | +0.0253 | 0.0025 | 0.1060 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | botiot | f1 | 0.9112 | 0.9077 | +0.0035 | 0.7331 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.1 | botiot | auc | 0.9691 | 0.9785 | -0.0094 | 0.0414 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | edgeiiot | f1 | 0.7645 | 0.7569 | +0.0076 | 0.3376 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | edgeiiot | auc | 0.8673 | 0.8669 | +0.0004 | 0.8650 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | toniot | f1 | 0.9278 | 0.9170 | +0.0108 | 0.0281 | 0.9826 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | toniot | auc | 0.9657 | 0.9684 | -0.0027 | 0.1763 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | botiot | f1 | 0.9482 | 0.9501 | -0.0019 | 0.4554 | 1.0000 | n.s. |
| fed_cssl_dp_w10_s1 | 0.2 | botiot | auc | 0.9867 | 0.9878 | -0.0010 | 0.1072 | 1.0000 | n.s. |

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
