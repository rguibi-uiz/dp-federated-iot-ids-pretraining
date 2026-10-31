# Correction v2: self-supervised re-run manifest audit (freeze round, 2026-10-31)

- **Script:** `scripts/ssl_rerun_manifest.py --reexec 12`, executed in this round.
- **Outputs:** machine-readable `ssl_rerun_manifest.json` (summary plus one record per run) and `ssl_rerun_manifest.csv`.
- **Provenance:** protocol `reports/CORRECTION_ssl_preprocessing_v2.md`, committed in `0c02cee` (2026-10-30 09:43:18 UTC) before any re-run. Original preprocessing: `prepare_clean.py` l.222/225 (train split). Corrected: `fedcssl/data.py: build_clients(preprocess="unlabeled")`. Logs: `archive/run_correction_ssl_v2_part{1,2}.log`. Results commit: `59b3098`.

## Dependency map (checked in code)
- Every run built by `build_clients` takes its features from the transform. That covers `run_grid.py` (centralized, FedAvg, FedProx, FedAvg+DP, FedProx+DP, Fed-CSSL, Fed-CSSL+DP every round and with warm-ups 5 and 10, masked reconstruction, at all label fractions and the 30 confirmatory seeds) and `run_linear_probe.py`. All of them were affected.
- **Not affected:** `build_public_private(preprocess="public")` (public-data runs, the α sweep) and `experiments/machine_disjoint/run.py` (public partition).

## Counts
| Category | Count |
|---|---|
| EXPECTED RUNS | 1,050 (990 grid, generated from the protocol's commands; 60 probe) |
| PRESENT RUNS | 1,050 |
| VERIFIED RUNS | 1,050 (990 grid: all checks below; 60 probe: present, re-written after the protocol, byte-different from archive) |
| MISSING RUNS | 0 |
| DUPLICATE RUNS | 0 (one file per configuration and seed by construction; no unexpected extra files under `outputs/`) |
| STALE RUNS | 0 (no file byte-identical to its archived pre-correction version) |
| INCONSISTENT RUNS | 0 |

**Per-run checks (grid):**
- the file exists and is valid JSON;
- seed, method, warm-up and μ in the file match its path;
- the path appears in the re-run logs;
- the modification time is after the protocol commit;
- the file differs from `archive/ssl_trainsplit_preproc/…`;
- for DP runs, for every selected client:
  - `dp_steps` = rounds × int(1/q), with q = 1/⌈m/64⌉ computed with integer arithmetic;
  - the sample rate equals 1/⌈m/64⌉;
  - ε_RDP is recomputed from (σ, q, steps) with Opacus' RDP accountant, to a relative tolerance of 1e-12;
  - ε_PRV ≤ ε_RDP.

**Exact re-execution:** a stratified sample of 12 runs over datasets and methods (centralized, FedAvg, FedProx, DP, Fed-CSSL every round and warm-up, masked reconstruction; 5–20% labels; confirmatory seeds), seed 20261031.
- Corrected mode: all 12 reproduce **exactly** (max |Δ| = 0).
- Train-split mode: none of the 12 reproduce (Δ up to 82 confusion-matrix counts).
- So the stored results come from the corrected preprocessing.

**Limitation of the accounting check:** ε recomputation and the training run share Opacus' RDP implementation. The independent elements are the integer step and sampling-rate derivation and the cross-check against the separate PRV accountant (ε_PRV ≤ ε_RDP in every client log).

## Mixed generations
Every main-text table and figure is generated from the current `outputs/`, `outputs_probe/`, `outputs_public*_v2` and `results/` artifacts. Two tables combine generations, by design:
- Table A2 compares original and corrected *public* preprocessing.
- Table A3 compares leaky and corrected Bot-IoT.

`results/confirmatory_rerun/` (PR-AUC of the pre-v2 runs) is no longer used by any table; the generator uses the PR-AUC stored in the v2 runs.

## Decisions recomputed in this round (`evaluate_*.py`)
- Follow-up: no variant passes; 2 significant losses.
- Confirmatory: CONFIRMED.
- Public-data and pilot decision files are byte-identical to before v2.
- Machine-disjoint: unchanged; its manifest and runs were not regenerated.
