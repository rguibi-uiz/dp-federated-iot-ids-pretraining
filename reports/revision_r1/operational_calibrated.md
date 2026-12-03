# Operational metrics on the evaluation half T, thresholds from the calibration half V (ε = 3)

Rules: 0.5 = fixed argmax; F = max F1 on V; P = FPR ≤ 1% on V. Prec@1% / @0.1%: precision at a simulated attack prevalence of 1% / 0.1% from TPR and FPR on T. Alarms/day: false alarms per 10^5 benign flows.

| Source | Setting | Model | AUC(T) | Rule | Prec | Recall | F1 | FPR | Prec@1% | Prec@0.1% | FA/day @1e5 | Degen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | DP scratch | 0.8910 | 0.5 | 0.845 | 0.743 | 0.775 | 0.1806 | 0.075 | 0.008 | 18058 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | DP scratch | 0.8910 | F | 0.757 | 0.833 | 0.791 | 0.2741 | 0.032 | 0.003 | 27407 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | DP scratch | 0.8910 | P | 0.985 | 0.460 | 0.625 | 0.0071 | 0.396 | 0.061 | 706 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Public + DP | 0.9108 | 0.5 | 0.878 | 0.736 | 0.793 | 0.1196 | 0.085 | 0.009 | 11958 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Public + DP | 0.9108 | F | 0.807 | 0.810 | 0.808 | 0.1952 | 0.042 | 0.004 | 19520 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Public + DP | 0.9108 | P | 0.990 | 0.631 | 0.770 | 0.0065 | 0.497 | 0.090 | 651 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Public only | 0.9100 | 0.5 | 0.849 | 0.760 | 0.798 | 0.1441 | 0.068 | 0.007 | 14409 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Public only | 0.9100 | F | 0.782 | 0.827 | 0.803 | 0.2327 | 0.036 | 0.004 | 23265 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Public only | 0.9100 | P | 0.989 | 0.633 | 0.772 | 0.0073 | 0.474 | 0.084 | 731 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Non-private | 0.9146 | 0.5 | 0.780 | 0.843 | 0.791 | 0.2884 | 0.170 | 0.050 | 28839 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Non-private | 0.9146 | F | 0.785 | 0.837 | 0.809 | 0.2330 | 0.037 | 0.004 | 23299 | 0 |
| outputs_public_confirm_v2 | edgeiiot_rand0.05 | Non-private | 0.9146 | P | 0.988 | 0.641 | 0.777 | 0.0079 | 0.455 | 0.077 | 793 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | DP scratch | 0.9681 | 0.5 | 0.952 | 0.931 | 0.941 | 0.0500 | 0.161 | 0.019 | 5002 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | DP scratch | 0.9681 | F | 0.948 | 0.962 | 0.955 | 0.0565 | 0.150 | 0.017 | 5649 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | DP scratch | 0.9681 | P | 0.958 | 0.406 | 0.537 | 0.0118 | 0.234 | 0.031 | 1185 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Public + DP | 0.9839 | 0.5 | 0.949 | 0.978 | 0.963 | 0.0560 | 0.150 | 0.017 | 5604 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Public + DP | 0.9839 | F | 0.953 | 0.977 | 0.965 | 0.0514 | 0.164 | 0.019 | 5138 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Public + DP | 0.9839 | P | 0.977 | 0.810 | 0.884 | 0.0205 | 0.289 | 0.039 | 2049 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Public only | 0.9845 | 0.5 | 0.953 | 0.978 | 0.965 | 0.0515 | 0.162 | 0.019 | 5152 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Public only | 0.9845 | F | 0.954 | 0.981 | 0.967 | 0.0506 | 0.171 | 0.020 | 5061 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Public only | 0.9845 | P | 0.977 | 0.773 | 0.861 | 0.0190 | 0.294 | 0.040 | 1904 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Non-private | 0.9881 | 0.5 | 0.953 | 0.937 | 0.934 | 0.0514 | 0.181 | 0.023 | 5138 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Non-private | 0.9881 | F | 0.955 | 0.990 | 0.972 | 0.0498 | 0.172 | 0.020 | 4980 | 0 |
| outputs_public_confirm_v2 | toniot_rand0.05 | Non-private | 0.9881 | P | 0.978 | 0.856 | 0.912 | 0.0202 | 0.303 | 0.041 | 2017 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | DP scratch | 0.9917 | 0.5 | 0.934 | 0.975 | 0.954 | 0.0684 | 0.127 | 0.014 | 6845 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | DP scratch | 0.9917 | F | 0.926 | 0.983 | 0.953 | 0.0790 | 0.114 | 0.013 | 7904 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | DP scratch | 0.9917 | P | 0.985 | 0.847 | 0.910 | 0.0131 | 0.405 | 0.064 | 1310 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Public + DP | 0.9982 | 0.5 | 0.976 | 0.988 | 0.982 | 0.0243 | 0.294 | 0.040 | 2432 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Public + DP | 0.9982 | F | 0.978 | 0.987 | 0.982 | 0.0226 | 0.332 | 0.051 | 2264 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Public + DP | 0.9982 | P | 0.994 | 0.965 | 0.980 | 0.0056 | 0.640 | 0.151 | 556 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Public only | 0.9980 | 0.5 | 0.986 | 0.982 | 0.984 | 0.0146 | 0.469 | 0.095 | 1457 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Public only | 0.9980 | F | 0.988 | 0.985 | 0.987 | 0.0115 | 0.492 | 0.095 | 1153 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Public only | 0.9980 | P | 0.995 | 0.954 | 0.974 | 0.0052 | 0.655 | 0.164 | 524 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Non-private | 0.9989 | 0.5 | 0.993 | 0.958 | 0.973 | 0.0069 | 0.643 | 0.229 | 692 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Non-private | 0.9989 | F | 0.993 | 0.989 | 0.991 | 0.0074 | 0.580 | 0.123 | 744 | 0 |
| outputs_public_confirm_v2 | botiot_rand0.05 | Non-private | 0.9989 | P | 0.995 | 0.977 | 0.986 | 0.0050 | 0.674 | 0.185 | 503 | 0 |
| outputs_public_srcip_v2 | edgeiiot | DP scratch | 0.7261 | 0.5 | 0.633 | 0.776 | 0.637 | 0.5990 | 0.028 | 0.003 | 59896 | 1 |
| outputs_public_srcip_v2 | edgeiiot | DP scratch | 0.7261 | F | 0.530 | 0.976 | 0.687 | 0.8654 | 0.011 | 0.001 | 86543 | 0 |
| outputs_public_srcip_v2 | edgeiiot | DP scratch | 0.7261 | P | 0.973 | 0.280 | 0.435 | 0.0078 | 0.271 | 0.036 | 777 | 0 |
| outputs_public_srcip_v2 | edgeiiot | Public + DP | 0.7589 | 0.5 | 0.647 | 0.775 | 0.666 | 0.5224 | 0.024 | 0.002 | 52238 | 2 |
| outputs_public_srcip_v2 | edgeiiot | Public + DP | 0.7589 | F | 0.573 | 0.931 | 0.708 | 0.7035 | 0.013 | 0.001 | 70347 | 1 |
| outputs_public_srcip_v2 | edgeiiot | Public + DP | 0.7589 | P | 0.976 | 0.308 | 0.468 | 0.0077 | 0.294 | 0.040 | 768 | 0 |
| outputs_public_srcip_v2 | edgeiiot | Public only | 0.6445 | 0.5 | 0.664 | 0.387 | 0.486 | 0.1956 | 0.020 | 0.002 | 19562 | 0 |
| outputs_public_srcip_v2 | edgeiiot | Public only | 0.6445 | F | 0.523 | 0.977 | 0.681 | 0.8924 | 0.011 | 0.001 | 89236 | 3 |
| outputs_public_srcip_v2 | edgeiiot | Public only | 0.6445 | P | 0.785 | 0.162 | 0.265 | 0.0029 | 0.391 | 0.228 | 288 | 0 |
| outputs_public_srcip_v2 | edgeiiot | Non-private | 0.8009 | 0.5 | 0.712 | 0.752 | 0.704 | 0.3755 | 0.030 | 0.003 | 37553 | 0 |
| outputs_public_srcip_v2 | edgeiiot | Non-private | 0.8009 | F | 0.668 | 0.841 | 0.739 | 0.4418 | 0.021 | 0.002 | 44175 | 0 |
| outputs_public_srcip_v2 | edgeiiot | Non-private | 0.8009 | P | 0.391 | 0.115 | 0.178 | 0.0028 | 0.120 | 0.016 | 276 | 0 |
| outputs_public_srcip_v2 | toniot | DP scratch | 0.9609 | 0.5 | 0.930 | 0.907 | 0.917 | 0.0751 | 0.130 | 0.015 | 7508 | 0 |
| outputs_public_srcip_v2 | toniot | DP scratch | 0.9609 | F | 0.944 | 0.950 | 0.947 | 0.0601 | 0.144 | 0.016 | 6011 | 0 |
| outputs_public_srcip_v2 | toniot | DP scratch | 0.9609 | P | 0.790 | 0.326 | 0.452 | 0.0124 | 0.186 | 0.023 | 1244 | 0 |
| outputs_public_srcip_v2 | toniot | Public + DP | 0.9755 | 0.5 | 0.935 | 0.977 | 0.955 | 0.0730 | 0.126 | 0.014 | 7295 | 0 |
| outputs_public_srcip_v2 | toniot | Public + DP | 0.9755 | F | 0.943 | 0.983 | 0.962 | 0.0637 | 0.140 | 0.016 | 6368 | 0 |
| outputs_public_srcip_v2 | toniot | Public + DP | 0.9755 | P | 0.811 | 0.427 | 0.541 | 0.0140 | 0.194 | 0.025 | 1398 | 0 |
| outputs_public_srcip_v2 | toniot | Public only | 0.9361 | 0.5 | 0.889 | 0.897 | 0.890 | 0.1170 | 0.094 | 0.010 | 11696 | 0 |
| outputs_public_srcip_v2 | toniot | Public only | 0.9361 | F | 0.902 | 0.964 | 0.931 | 0.1145 | 0.094 | 0.010 | 11452 | 0 |
| outputs_public_srcip_v2 | toniot | Public only | 0.9361 | P | 0.578 | 0.223 | 0.311 | 0.0079 | 0.129 | 0.016 | 791 | 0 |
| outputs_public_srcip_v2 | toniot | Non-private | 0.9774 | 0.5 | 0.935 | 0.960 | 0.946 | 0.0728 | 0.146 | 0.017 | 7282 | 0 |
| outputs_public_srcip_v2 | toniot | Non-private | 0.9774 | F | 0.939 | 0.975 | 0.957 | 0.0677 | 0.137 | 0.016 | 6766 | 0 |
| outputs_public_srcip_v2 | toniot | Non-private | 0.9774 | P | 0.972 | 0.651 | 0.756 | 0.0178 | 0.268 | 0.036 | 1782 | 0 |
| outputs_public_srcip_v2 | botiot | DP scratch | 0.9911 | 0.5 | 0.940 | 0.969 | 0.954 | 0.0623 | 0.146 | 0.017 | 6226 | 0 |
| outputs_public_srcip_v2 | botiot | DP scratch | 0.9911 | F | 0.930 | 0.980 | 0.954 | 0.0737 | 0.122 | 0.014 | 7369 | 0 |
| outputs_public_srcip_v2 | botiot | DP scratch | 0.9911 | P | 0.984 | 0.842 | 0.907 | 0.0137 | 0.391 | 0.061 | 1373 | 0 |
| outputs_public_srcip_v2 | botiot | Public + DP | 0.9967 | 0.5 | 0.977 | 0.977 | 0.977 | 0.0232 | 0.348 | 0.057 | 2317 | 0 |
| outputs_public_srcip_v2 | botiot | Public + DP | 0.9967 | F | 0.976 | 0.988 | 0.982 | 0.0239 | 0.307 | 0.043 | 2390 | 0 |
| outputs_public_srcip_v2 | botiot | Public + DP | 0.9967 | P | 0.893 | 0.789 | 0.834 | 0.0059 | 0.525 | 0.117 | 587 | 0 |
| outputs_public_srcip_v2 | botiot | Public only | 0.9889 | 0.5 | 0.932 | 0.989 | 0.959 | 0.0732 | 0.128 | 0.015 | 7317 | 0 |
| outputs_public_srcip_v2 | botiot | Public only | 0.9889 | F | 0.944 | 0.988 | 0.965 | 0.0589 | 0.154 | 0.018 | 5891 | 0 |
| outputs_public_srcip_v2 | botiot | Public only | 0.9889 | P | 0.691 | 0.529 | 0.595 | 0.0069 | 0.328 | 0.061 | 692 | 0 |
| outputs_public_srcip_v2 | botiot | Non-private | 0.9990 | 0.5 | 0.989 | 0.980 | 0.984 | 0.0115 | 0.555 | 0.154 | 1153 | 0 |
| outputs_public_srcip_v2 | botiot | Non-private | 0.9990 | F | 0.992 | 0.989 | 0.990 | 0.0083 | 0.575 | 0.126 | 828 | 0 |
| outputs_public_srcip_v2 | botiot | Non-private | 0.9990 | P | 0.995 | 0.981 | 0.988 | 0.0053 | 0.662 | 0.175 | 535 | 0 |
| machine_disjoint | toniot_split0 | DP scratch | 0.8140 | 0.5 | 0.867 | 0.875 | 0.870 | 0.2389 | 0.037 | 0.004 | 23892 | 0 |
| machine_disjoint | toniot_split0 | DP scratch | 0.8140 | F | 0.867 | 0.920 | 0.892 | 0.2525 | 0.037 | 0.004 | 25248 | 0 |
| machine_disjoint | toniot_split0 | DP scratch | 0.8140 | P | 0.000 | 0.000 | 0.000 | 0.0023 | 0.000 | 0.000 | 227 | 0 |
| machine_disjoint | toniot_split0 | Public + DP | 0.8983 | 0.5 | 0.880 | 0.933 | 0.906 | 0.2245 | 0.041 | 0.004 | 22446 | 0 |
| machine_disjoint | toniot_split0 | Public + DP | 0.8983 | F | 0.876 | 0.997 | 0.932 | 0.2505 | 0.039 | 0.004 | 25047 | 0 |
| machine_disjoint | toniot_split0 | Public + DP | 0.8983 | P | 0.058 | 0.000 | 0.001 | 0.0038 | 0.000 | 0.000 | 383 | 0 |
| machine_disjoint | toniot_split0 | Public only | 0.8908 | 0.5 | 0.901 | 0.570 | 0.697 | 0.1111 | 0.049 | 0.005 | 11106 | 0 |
| machine_disjoint | toniot_split0 | Public only | 0.8908 | F | 0.869 | 0.997 | 0.928 | 0.2680 | 0.037 | 0.004 | 26799 | 0 |
| machine_disjoint | toniot_split0 | Public only | 0.8908 | P | 0.059 | 0.000 | 0.001 | 0.0038 | 0.000 | 0.000 | 376 | 0 |
| machine_disjoint | toniot_split0 | Non-private | 0.9247 | 0.5 | 0.895 | 0.978 | 0.934 | 0.2041 | 0.046 | 0.005 | 20409 | 0 |
| machine_disjoint | toniot_split0 | Non-private | 0.9247 | F | 0.909 | 0.975 | 0.940 | 0.1738 | 0.057 | 0.006 | 17379 | 0 |
| machine_disjoint | toniot_split0 | Non-private | 0.9247 | P | 0.953 | 0.128 | 0.220 | 0.0073 | 0.267 | 0.056 | 733 | 0 |
| machine_disjoint | toniot_split1 | DP scratch | 0.9256 | 0.5 | 0.941 | 0.943 | 0.942 | 0.0957 | 0.091 | 0.010 | 9565 | 0 |
| machine_disjoint | toniot_split1 | DP scratch | 0.9256 | F | 0.930 | 0.973 | 0.951 | 0.1198 | 0.077 | 0.008 | 11982 | 0 |
| machine_disjoint | toniot_split1 | DP scratch | 0.9256 | P | 0.454 | 0.012 | 0.023 | 0.0089 | 0.014 | 0.001 | 886 | 0 |
| machine_disjoint | toniot_split1 | Public + DP | 0.9202 | 0.5 | 0.943 | 0.971 | 0.957 | 0.0951 | 0.094 | 0.010 | 9509 | 0 |
| machine_disjoint | toniot_split1 | Public + DP | 0.9202 | F | 0.941 | 0.997 | 0.968 | 0.1026 | 0.090 | 0.010 | 10259 | 0 |
| machine_disjoint | toniot_split1 | Public + DP | 0.9202 | P | 0.586 | 0.014 | 0.026 | 0.0120 | 0.010 | 0.001 | 1197 | 0 |
| machine_disjoint | toniot_split1 | Public only | 0.4933 | 0.5 | 0.487 | 0.236 | 0.313 | 0.4586 | 0.008 | 0.001 | 45864 | 0 |
| machine_disjoint | toniot_split1 | Public only | 0.4933 | F | 0.728 | 0.999 | 0.842 | 0.6097 | 0.016 | 0.002 | 60965 | 0 |
| machine_disjoint | toniot_split1 | Public only | 0.4933 | P | 0.315 | 0.008 | 0.015 | 0.0085 | 0.005 | 0.001 | 854 | 0 |
| machine_disjoint | toniot_split1 | Non-private | 0.9491 | 0.5 | 0.928 | 0.828 | 0.836 | 0.0819 | 0.088 | 0.010 | 8185 | 0 |
| machine_disjoint | toniot_split1 | Non-private | 0.9491 | F | 0.954 | 0.992 | 0.973 | 0.0785 | 0.117 | 0.013 | 7850 | 0 |
| machine_disjoint | toniot_split1 | Non-private | 0.9491 | P | 0.958 | 0.120 | 0.211 | 0.0079 | 0.133 | 0.015 | 790 | 0 |
| machine_disjoint | toniot_split2 | DP scratch | 0.6419 | 0.5 | 0.562 | 0.946 | 0.705 | 0.3867 | 0.024 | 0.002 | 38674 | 0 |
| machine_disjoint | toniot_split2 | DP scratch | 0.6419 | F | 0.575 | 0.988 | 0.727 | 0.3844 | 0.025 | 0.003 | 38444 | 0 |
| machine_disjoint | toniot_split2 | DP scratch | 0.6419 | P | 0.349 | 0.009 | 0.017 | 0.0072 | 0.022 | 0.002 | 716 | 0 |
| machine_disjoint | toniot_split2 | Public + DP | 0.6373 | 0.5 | 0.531 | 0.959 | 0.682 | 0.4519 | 0.022 | 0.002 | 45185 | 0 |
| machine_disjoint | toniot_split2 | Public + DP | 0.6373 | F | 0.540 | 0.989 | 0.698 | 0.4488 | 0.022 | 0.002 | 44880 | 0 |
| machine_disjoint | toniot_split2 | Public + DP | 0.6373 | P | 0.031 | 0.001 | 0.002 | 0.0042 | 0.001 | 0.000 | 417 | 0 |
| machine_disjoint | toniot_split2 | Public only | 0.8480 | 0.5 | 0.726 | 0.939 | 0.803 | 0.2563 | 0.099 | 0.011 | 25627 | 0 |
| machine_disjoint | toniot_split2 | Public only | 0.8480 | F | 0.772 | 0.943 | 0.837 | 0.1906 | 0.105 | 0.012 | 19060 | 0 |
| machine_disjoint | toniot_split2 | Public only | 0.8480 | P | 0.000 | 0.000 | 0.000 | 0.0046 | 0.000 | 0.000 | 461 | 0 |
| machine_disjoint | toniot_split2 | Non-private | 0.6798 | 0.5 | 0.560 | 0.897 | 0.689 | 0.3701 | 0.024 | 0.002 | 37012 | 0 |
| machine_disjoint | toniot_split2 | Non-private | 0.6798 | F | 0.576 | 0.990 | 0.729 | 0.3824 | 0.025 | 0.003 | 38245 | 0 |
| machine_disjoint | toniot_split2 | Non-private | 0.6798 | P | 0.732 | 0.099 | 0.163 | 0.0080 | 0.089 | 0.010 | 797 | 0 |
| machine_disjoint | botiot_split0 | DP scratch | 0.9768 | 0.5 | 0.768 | 0.972 | 0.853 | 0.1990 | 0.063 | 0.007 | 19897 | 0 |
| machine_disjoint | botiot_split0 | DP scratch | 0.9768 | F | 0.887 | 0.919 | 0.900 | 0.0745 | 0.137 | 0.016 | 7453 | 0 |
| machine_disjoint | botiot_split0 | DP scratch | 0.9768 | P | 0.974 | 0.765 | 0.857 | 0.0122 | 0.393 | 0.061 | 1220 | 0 |
| machine_disjoint | botiot_split0 | Public + DP | 0.9961 | 0.5 | 0.957 | 0.989 | 0.972 | 0.0275 | 0.272 | 0.036 | 2747 | 0 |
| machine_disjoint | botiot_split0 | Public + DP | 0.9961 | F | 0.973 | 0.978 | 0.976 | 0.0164 | 0.384 | 0.059 | 1640 | 0 |
| machine_disjoint | botiot_split0 | Public + DP | 0.9961 | P | 0.979 | 0.962 | 0.970 | 0.0126 | 0.435 | 0.071 | 1261 | 0 |
| machine_disjoint | botiot_split0 | Public only | 0.9961 | 0.5 | 0.974 | 0.972 | 0.973 | 0.0160 | 0.386 | 0.059 | 1599 | 0 |
| machine_disjoint | botiot_split0 | Public only | 0.9961 | F | 0.971 | 0.986 | 0.978 | 0.0180 | 0.366 | 0.055 | 1804 | 0 |
| machine_disjoint | botiot_split0 | Public only | 0.9961 | P | 0.978 | 0.958 | 0.968 | 0.0132 | 0.423 | 0.068 | 1322 | 0 |
| machine_disjoint | botiot_split0 | Non-private | 0.9682 | 0.5 | 0.793 | 0.987 | 0.875 | 0.1725 | 0.071 | 0.008 | 17253 | 0 |
| machine_disjoint | botiot_split0 | Non-private | 0.9682 | F | 0.865 | 0.983 | 0.920 | 0.0937 | 0.096 | 0.010 | 9370 | 0 |
| machine_disjoint | botiot_split0 | Non-private | 0.9682 | P | 0.960 | 0.393 | 0.532 | 0.0070 | 0.360 | 0.057 | 697 | 0 |
| machine_disjoint | botiot_split1 | DP scratch | 0.9859 | 0.5 | 0.870 | 0.980 | 0.922 | 0.1029 | 0.088 | 0.009 | 10290 | 0 |
| machine_disjoint | botiot_split1 | DP scratch | 0.9859 | F | 0.896 | 0.968 | 0.930 | 0.0805 | 0.126 | 0.014 | 8052 | 0 |
| machine_disjoint | botiot_split1 | DP scratch | 0.9859 | P | 0.989 | 0.809 | 0.890 | 0.0065 | 0.562 | 0.115 | 651 | 0 |
| machine_disjoint | botiot_split1 | Public + DP | 0.9829 | 0.5 | 0.937 | 0.990 | 0.963 | 0.0465 | 0.183 | 0.022 | 4654 | 0 |
| machine_disjoint | botiot_split1 | Public + DP | 0.9829 | F | 0.949 | 0.987 | 0.967 | 0.0375 | 0.210 | 0.026 | 3754 | 0 |
| machine_disjoint | botiot_split1 | Public + DP | 0.9829 | P | 0.000 | 0.000 | 0.000 | 0.0000 | 0.000 | 0.000 | 0 | 0 |
| machine_disjoint | botiot_split1 | Public only | 0.9826 | 0.5 | 0.857 | 0.996 | 0.917 | 0.1346 | 0.120 | 0.014 | 13464 | 0 |
| machine_disjoint | botiot_split1 | Public only | 0.9826 | F | 0.950 | 0.993 | 0.971 | 0.0367 | 0.215 | 0.026 | 3671 | 0 |
| machine_disjoint | botiot_split1 | Public only | 0.9826 | P | 0.000 | 0.000 | 0.000 | 0.0000 | 0.000 | 0.000 | 0 | 0 |
| machine_disjoint | botiot_split1 | Non-private | 0.9621 | 0.5 | 0.875 | 0.989 | 0.928 | 0.1007 | 0.096 | 0.010 | 10065 | 0 |
| machine_disjoint | botiot_split1 | Non-private | 0.9621 | F | 0.894 | 0.988 | 0.939 | 0.0823 | 0.108 | 0.012 | 8230 | 0 |
| machine_disjoint | botiot_split1 | Non-private | 0.9621 | P | 0.953 | 0.293 | 0.442 | 0.0095 | 0.236 | 0.030 | 947 | 0 |
| machine_disjoint | botiot_split2 | DP scratch | 0.9795 | 0.5 | 0.933 | 0.922 | 0.927 | 0.0650 | 0.131 | 0.015 | 6495 | 0 |
| machine_disjoint | botiot_split2 | DP scratch | 0.9795 | F | 0.937 | 0.927 | 0.932 | 0.0616 | 0.132 | 0.015 | 6163 | 0 |
| machine_disjoint | botiot_split2 | DP scratch | 0.9795 | P | 0.987 | 0.665 | 0.794 | 0.0086 | 0.441 | 0.073 | 864 | 0 |
| machine_disjoint | botiot_split2 | Public + DP | 0.9944 | 0.5 | 0.985 | 0.966 | 0.976 | 0.0146 | 0.403 | 0.063 | 1462 | 0 |
| machine_disjoint | botiot_split2 | Public + DP | 0.9944 | F | 0.979 | 0.984 | 0.982 | 0.0204 | 0.329 | 0.047 | 2043 | 0 |
| machine_disjoint | botiot_split2 | Public + DP | 0.9944 | P | 0.988 | 0.942 | 0.964 | 0.0113 | 0.459 | 0.078 | 1130 | 0 |
| machine_disjoint | botiot_split2 | Public only | 0.9951 | 0.5 | 0.981 | 0.988 | 0.984 | 0.0193 | 0.343 | 0.049 | 1927 | 0 |
| machine_disjoint | botiot_split2 | Public only | 0.9951 | F | 0.980 | 0.991 | 0.985 | 0.0203 | 0.332 | 0.047 | 2027 | 0 |
| machine_disjoint | botiot_split2 | Public only | 0.9951 | P | 0.987 | 0.970 | 0.978 | 0.0126 | 0.438 | 0.072 | 1262 | 0 |
| machine_disjoint | botiot_split2 | Non-private | 0.9949 | 0.5 | 0.979 | 0.970 | 0.974 | 0.0209 | 0.334 | 0.049 | 2093 | 0 |
| machine_disjoint | botiot_split2 | Non-private | 0.9949 | F | 0.978 | 0.985 | 0.982 | 0.0214 | 0.320 | 0.045 | 2143 | 0 |
| machine_disjoint | botiot_split2 | Non-private | 0.9949 | P | 0.988 | 0.893 | 0.938 | 0.0108 | 0.458 | 0.078 | 1080 | 0 |
| machine_disjoint | botiot_split3 | DP scratch | 0.9052 | 0.5 | 0.731 | 0.987 | 0.829 | 0.2769 | 0.067 | 0.007 | 27690 | 0 |
| machine_disjoint | botiot_split3 | DP scratch | 0.9052 | F | 0.841 | 0.937 | 0.881 | 0.1293 | 0.159 | 0.020 | 12930 | 0 |
| machine_disjoint | botiot_split3 | DP scratch | 0.9052 | P | 0.395 | 0.372 | 0.383 | 0.0054 | 0.226 | 0.046 | 537 | 0 |
| machine_disjoint | botiot_split3 | Public + DP | 0.9970 | 0.5 | 0.969 | 0.989 | 0.979 | 0.0202 | 0.345 | 0.051 | 2016 | 0 |
| machine_disjoint | botiot_split3 | Public + DP | 0.9970 | F | 0.986 | 0.981 | 0.983 | 0.0087 | 0.533 | 0.102 | 868 | 0 |
| machine_disjoint | botiot_split3 | Public + DP | 0.9970 | P | 0.985 | 0.981 | 0.983 | 0.0095 | 0.511 | 0.094 | 951 | 0 |
| machine_disjoint | botiot_split3 | Public only | 0.9967 | 0.5 | 0.975 | 0.986 | 0.981 | 0.0157 | 0.406 | 0.065 | 1571 | 0 |
| machine_disjoint | botiot_split3 | Public only | 0.9967 | F | 0.985 | 0.981 | 0.983 | 0.0096 | 0.512 | 0.095 | 961 | 0 |
| machine_disjoint | botiot_split3 | Public only | 0.9967 | P | 0.984 | 0.974 | 0.979 | 0.0098 | 0.501 | 0.091 | 982 | 0 |
| machine_disjoint | botiot_split3 | Non-private | 0.9957 | 0.5 | 0.964 | 0.977 | 0.971 | 0.0228 | 0.317 | 0.045 | 2284 | 0 |
| machine_disjoint | botiot_split3 | Non-private | 0.9957 | F | 0.967 | 0.985 | 0.976 | 0.0211 | 0.327 | 0.046 | 2109 | 0 |
| machine_disjoint | botiot_split3 | Non-private | 0.9957 | P | 0.794 | 0.669 | 0.723 | 0.0031 | 0.555 | 0.150 | 310 | 0 |
