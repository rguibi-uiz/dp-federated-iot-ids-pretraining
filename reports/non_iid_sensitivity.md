# Sensitivity to client heterogeneity (exploratory)

Edge-IIoTset, random 5% public pool, public-only preprocessing, ε = 3 (σ re-calibrated per run), seeds 200–209. α = 0.5 is the corrected re-run R1.

| Dirichlet α | Mean σ | DP scratch | Public + DP | Public only | Δ_init | Δ_private |
|---|---|---|---|---|---|---|
| 0.1 | 3.00 | 0.8777 ± 0.0158 | 0.9073 ± 0.0030 | 0.9087 | +0.0297 | -0.0013 |
| 0.5 | 2.63 | 0.8858 ± 0.0052 | 0.9083 ± 0.0027 | 0.9087 | +0.0226 | -0.0003 |
| 1 | 1.88 | 0.8909 ± 0.0034 | 0.9091 ± 0.0015 | 0.9087 | +0.0182 | +0.0005 |
