# CORRECTION PROTOCOL v2: self-supervised preprocessing fitted on protected labeled records (2026-10-30, before any rerun)

**Status:** correction found during the final privacy audit, after all original results (and correction v1) were seen.
Not anticipated by any original plan. Original plans and decision rules are unchanged and are re-applied as is.

## 1. Finding
In the self-supervised setting (Section 6 of the paper; `run_grid.py`, `run_linear_probe.py`), the model inputs are
`data_clean/<ds>/X_train.npy`, produced by `data_prep/prepare_clean.py`:
- `select_columns_train_only` chooses the columns;
- `fit_transform_train_only` fits the medians and the StandardScaler.

Both are fitted on the **whole training split**, before `fedcssl/data.py: build_clients` partitions it into clients and labeled/unlabeled pools. The transform therefore depends on every client's labeled pool L_k. It is not privatized, and it is not among the public quantities of Proposition 1. Exclusion (ii) ("the proposition holds for the labeled pool, conditional on U_k") is therefore not true for the implemented pipeline.

## 2. Fix (smallest change that makes the stated guarantee true)
`build_clients(..., preprocess="unlabeled")`, the new default, fits the same three steps (`fit_public_preprocessing`: columns >50% missing or constant dropped, median imputation, standardization) on the union of all clients' unlabeled pools ∪_j U_j. It then applies the fixed transform to labeled, unlabeled and test rows. The unlabeled pools are already conditioned on in exclusion (ii), so the guarantee for L_k becomes conditional on {U_j}, as stated.
- Partitions, labeled/unlabeled splits, declared sizes m_k, seeds and all hyperparameters are unchanged; the random draws are identical.
- `preprocess="trainsplit"` reproduces the old features, for the archived runs.

## 3. Affected experiments (rerun with identical code, seeds and rules; only the features change)
- All runs under `outputs/` for Edge-IIoTset, TON-IoT and Bot-IoT, 990 in total:
  - main grid at 20% labels: centralized, FedAvg, FedProx (3 values of μ), each with and without DP; Fed-CSSL with and without DP;
  - follow-up at 5% and 10% labels;
  - warm-ups 5 and 10 at 5%, 10% and 20% labels;
  - the 30-seed confirmatory runs (seeds 100–129);
  - masked-feature reconstruction (exploratory).
- Linear probe (`outputs_probe/`, 60 runs, exploratory, non-private): same features, rerun for consistency.
- Non-private baselines (centralized, FedAvg, FedProx, Fed-CSSL) are matched baselines and use the same transform.

**Not affected:**
- Public-data experiments (`outputs_public*`): the transform is fitted on the public pool C.
- Machine-disjoint experiments: the transform is fitted on the public partition.
- The public pilot.

The legacy-preprocessing public runs are already excluded (exclusion iii).

## 4. Execution
- Old outputs move to `archive/ssl_trainsplit_preproc/`. Pre-correction reports, tables and manuscript are snapshotted in `archive/pre_correction_v2/`.
- Commands:
  ```
  run_grid.py --datasets edgeiiot toniot botiot --seeds 0-9
  run_followup.sh
  run_grid.py --seeds 100-129 --label-frac 0.05 --methods fedavg_dp fed_cssl_dp --warmups 5
  run_grid.py --methods fed_mfr_dp --warmups none,5
  run_linear_probe.py
  ```
  This is the same as `run_correction_ssl_v2.sh`.
- Afterwards, rerun `summarize.py`, `evaluate_followup.py`, `evaluate_confirmatory.py`, `analyze_exploratory.py` and the table/figure generators. Privacy budgets are recomputed by the runs themselves; σ = 1 is fixed in this grid, so ε depends only on m_k and the schedule, both unchanged.

## 5. Expected impact (stated before the runs)
The unlabeled pools hold 80–95% of the training rows, so the fitted medians, means and standard deviations should be close to the train-split values, and the column set may differ by at most a few near-constant columns. We expect small metric changes. Decisions near their thresholds (for example, the confirmatory TON-IoT AUC check, Holm p = 0.071; follow-up comparisons near p = 0.05) may change in either direction. Whatever the reruns give is reported.

## 6. Manuscript
- Section 3 lists the unlabeled pools and the transform fitted on them among the conditioned quantities.
- Section 4.1 states the fitting population.
- Figure 1 is checked.
- All self-supervised numbers are replaced by the corrected ones, and every changed verdict is reported.
