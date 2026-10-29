# Experiment provenance

Machine-readable: `manifests/experiment_manifest.csv` (one row per run: family, dataset, dataset hash,
method, seed, label/public fraction, mode, α, target ε, δ, σ, ε RDP/PRV, rounds, optimizer, lr, batch,
warm-up, μ, F1, AUC, output path). `manifests/manifest_meta.json` records the git commit and dataset hashes.

| Family | Entry point | Seeds | Plan committed before runs | Output | Status |
|---|---|---|---|---|---|
| Main grid, 20% labels | `run_grid.py` | 0–9 | no (first grid; stated in the paper) | `outputs/<ds>/lf0.2/` | VERIFIED; 2 runs REPRODUCED bit-exactly |
| Contrastive follow-up | `run_followup.sh` | 0–9 | `PREDECLARED_followup.md` | `outputs/<ds>/lf{0.05,0.1,0.2}/` | VERIFIED |
| Contrastive confirmatory | `run_grid.py` | 100–129 | `PREDECLARED_confirmatory.md` | `outputs/<ds>/lf0.05/` | VERIFIED; 1 run REPRODUCED |
| Public pilot | `run_public_pilot.py` | 0–4 | `PREDECLARED_public_pilot.md` | `outputs_public/` | VERIFIED (legacy preprocessing) |
| Public confirmatory (original) | `run_public_confirm.py` | 200–209 | `PREDECLARED_public_confirmatory.md` | `outputs_public_confirm/` | INVALID as end-to-end DP (private statistics in preprocessing); 1 run REPRODUCED |
| Public confirmatory (corrected) | `run_public_confirm.py --preprocess public` | 200–209 | `PLAN_2026-10-27_audit_corrections.md` (R1) | `outputs_public_confirm_v2/` | VERIFIED |
| Source-IP (original) | `run_public_srcip.py` | 300–309 | `PREDECLARED_public_srcip.md` | `outputs_public_srcip/` | INVALID as end-to-end DP; 1 run REPRODUCED |
| Source-IP (corrected) | `run_public_srcip.py --preprocess public` | 300–309 | plan R2 | `outputs_public_srcip_v2/` | VERIFIED |
| E1 masked reconstruction | `run_grid.py --methods fed_mfr_dp` | 0–9 | plan E1 | `outputs/<ds>/lf0.2/fed_mfr_*` | VERIFIED (exploratory) |
| E2 linear probe | `run_linear_probe.py` | 0–4 | plan E2 | `outputs_probe/` | VERIFIED (exploratory) |
| E3 α sensitivity | `run_alpha.py` | 200–209 | plan E3 | `outputs_alpha/` | VERIFIED (exploratory) |
| E4 costs | `scripts/measure_costs.py` | – | plan E4 | `reports/deployment_costs.json` | VERIFIED (workstation only) |

"VERIFIED" = produced by the inspected code, stored with full configuration, and consistent with the
decision reports (tests). "REPRODUCED" = re-executed and matched (`reports/reproduction_check.json`).
