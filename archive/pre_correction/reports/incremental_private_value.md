# Incremental value of private federated training (corrected runs)

Δ_init = AUC(public + DP) − AUC(DP from scratch); Δ_private = AUC(public + DP) − AUC(public only). Mean ± sd [95% CI half-width] over 10 seeds. Holm p-values only where the comparison belongs to a pre-declared family (14-test confirmatory family for Δ_init; 12-test source-IP family for both Δ in the source-IP rows). Δ_private on random pools was not in any pre-declared family and is descriptive.

| Setting | ε | Δ_init | Holm p | Δ_private | Holm p |
|---|---|---|---|---|---|
| Edge-IIoTset, random 5% | 3 | +0.0226 ± 0.0059 [±0.0042] | 8.23e-06 | -0.0003 ± 0.0026 [±0.0019] | descriptive |
| Edge-IIoTset, random 5% | 8 | +0.0134 ± 0.0050 [±0.0036] | 0.000105 | +0.0013 ± 0.0031 [±0.0022] | descriptive |
| TON-IoT, random 5% | 3 | +0.0154 ± 0.0046 [±0.0033] | 2.08e-05 | -0.0000 ± 0.0017 [±0.0012] | descriptive |
| TON-IoT, random 5% | 8 | +0.0112 ± 0.0027 [±0.0019] | 4.26e-06 | +0.0003 ± 0.0016 [±0.0012] | descriptive |
| Bot-IoT, random 5% | 3 | +0.0003 ± 0.0003 [±0.0002] | 0.0214 | +0.0003 ± 0.0005 [±0.0004] | descriptive |
| Bot-IoT, random 5% | 8 | +0.0003 ± 0.0004 [±0.0003] | 0.0279 | +0.0004 ± 0.0006 [±0.0004] | descriptive |
| Edge-IIoTset, random 20% | 3 | +0.0265 ± 0.0090 [±0.0064] | 5.81e-05 | -0.0096 ± 0.0047 [±0.0033] | descriptive |
| Edge-IIoTset, random 20% | 8 | +0.0191 ± 0.0077 [±0.0055] | 0.000174 | -0.0062 ± 0.0037 [±0.0026] | descriptive |
| TON-IoT, random 20% | 3 | +0.0192 ± 0.0021 [±0.0015] | 4.94e-09 | -0.0005 ± 0.0006 [±0.0004] | descriptive |
| TON-IoT, random 20% | 8 | +0.0154 ± 0.0016 [±0.0011] | 2.55e-09 | -0.0004 ± 0.0007 [±0.0005] | descriptive |
| Bot-IoT, random 20% | 3 | +0.0007 ± 0.0005 [±0.0003] | 0.00369 | -0.0000 ± 0.0000 [±0.0000] | descriptive |
| Bot-IoT, random 20% | 8 | +0.0006 ± 0.0004 [±0.0003] | 0.00289 | +0.0000 ± 0.0000 [±0.0000] | descriptive |
| TON-IoT, other machines | 3 | +0.0111 ± 0.0046 [±0.0033] | 0.000176 | +0.0398 ± 0.0399 [±0.0285] | descriptive |
| TON-IoT, other machines | 8 | +0.0118 ± 0.0072 [±0.0051] | 0.00289 | +0.0428 ± 0.0396 [±0.0283] | descriptive |
| Edge-IIoTset, other machines (300–309) | 3 | +0.0365 ± 0.0431 [±0.0308] | 0.125 | +0.1071 ± 0.0473 [±0.0338] | 0.000476 |
| Edge-IIoTset, other machines (300–309) | 8 | +0.0461 ± 0.0370 [±0.0265] | 0.0204 | +0.1245 ± 0.0419 [±0.0300] | 6.82e-05 |
| TON-IoT, other machines (300–309) | 3 | +0.0124 ± 0.0061 [±0.0044] | 0.000953 | +0.0411 ± 0.0586 [±0.0419] | 0.164 |
| TON-IoT, other machines (300–309) | 8 | +0.0105 ± 0.0035 [±0.0025] | 6.82e-05 | +0.0444 ± 0.0590 [±0.0422] | 0.164 |
| Bot-IoT, other machines (300–309) | 3 | +0.0010 ± 0.0006 [±0.0004] | 0.0017 | +0.0002 ± 0.0004 [±0.0003] | 0.177 |
| Bot-IoT, other machines (300–309) | 8 | +0.0009 ± 0.0004 [±0.0003] | 0.000337 | +0.0002 ± 0.0004 [±0.0003] | 0.177 |

Source-IP pre-declared rule re-applied to the corrected runs: datasets where public + DP beats both baselines at ε = 3: none → **NOT CONFIRMED**.

