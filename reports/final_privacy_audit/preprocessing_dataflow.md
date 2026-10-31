# Preprocessing data-flow audit (final privacy audit, 2026-10-30)

Question: **does the self-supervised (Setup A) preprocessing use protected labeled records outside the DP mechanism?**
Answer for the pipeline as it was until commit `874ca7e`: **yes.** It is corrected in correction v2 (`reports/CORRECTION_ssl_preprocessing_v2.md`).

## 1. Implemented pipeline, Setup A (self-supervised experiments: `run_grid.py`, `run_linear_probe.py`)

**Before correction v2:**

Raw CSVs → `prepare_clean.py`:
1. `strip_columns` (l.88): header strip, label, identifier drop;
2. `encode` (l.116);
3. `deduplicate` (l.135): exact duplicates and conflicting labels, over **all** rows;
4. `balance` (l.150): class undersampling;
5. `train_test_split` (l.220, seed 42, stratified);
6. `select_columns_train_only(train)` (l.222);
7. `rededup_after_selection` (l.223);
8. `fit_transform_train_only(train, test)` (l.225): medians and StandardScaler on **all training rows**;
9. test-row collision removal (l.229–230);
10. save `X_train`, `X_test`, `Xraw_*`, `y_*`, `g_*` (l.248).

`fedcssl/data.py`:

11. `build_clients` loads the **already transformed** `X_train` (l.10–12, l.50);
12. Dirichlet partition and per-client labeled/unlabeled split (`split_indices`, l.29–37; formerly inline).

`fedcssl/train.py: run_federated`:

13. `set_seed` (l.231);
14. data-independent schedule (l.238);
15. model init with input width = number of kept columns (l.242);
16. per round, for each selected client: SSL step on `X_u` only (`cssl_pretrain`/`mfr_pretrain`, l.96/113), then DP-SGD on `X_l` (`supervised`, l.257), then FedAvg with weights m_k (l.264);
17. round-30 model released.

The preprocessing (steps 6–8) is fitted **before** step 12 creates the protected labeled pools L_k, on a population that contains all of them.

**After correction v2:**

Steps 1–5, 7 and 10 are unchanged and remain benchmark construction. Steps 6 and 8 are no longer used for model inputs. Instead, `build_clients(preprocess="unlabeled")` (l.40–64):
- performs step 12 first, on the same seed and the same draws;
- then calls `fit_public_preprocessing` (`fedcssl/public.py` l.40) on `Xraw_train[∪_j U_j]`;
- then applies the fixed transform to L_k, U_k and the test rows.

## 2. Dependency table (Setup A)

| Operation | Source | Fitted on (before v2) | Fitted on (after v2) | Depends on protected L_k? before / after | Influences released model? | Under the accountant? |
|---|---|---|---|---|---|---|
| Header normalization, label definition, identifier drop | prepare_clean.py l.88 | row-wise, fixed rules | same | no / no | yes (feature set) | n/a (data-independent) |
| Categorical encoding (category codes) | l.116 | all rows (vocabulary) | same | yes / yes, **benchmark construction** (excl. i) | yes | no |
| Exact dedup, conflicting-label removal | l.135 | all rows | same | yes / yes, excl. (i) | which records exist | no |
| Class balancing | l.150 | all rows | same | yes / yes, excl. (i) | which records exist | no |
| Train/test split | l.220 | all rows (stratified) | same | yes / yes, excl. (i) | which records exist | no |
| Column filter (>50% missing, constant) | l.159 (old); public.py l.40 (new) | training split (incl. **all L_k**) | ∪_j U_j | **yes / no** | yes (input width, features) | no → conditioned on U |
| Re-dedup on kept columns | l.165 | training split | same (removed 0 training rows in all datasets) | formally yes; empirically no effect / unchanged, excl. (i) | no (0 rows) | no |
| Median imputation | l.181 (old); public.py l.40 (new) | training split (incl. L_k) | ∪_j U_j | **yes / no** | yes | no → conditioned |
| Standardization (mean, std) | l.181 (old); public.py l.40 (new) | training split (incl. L_k) | ∪_j U_j | **yes / no** | yes | no → conditioned |
| Test-row collision removal | l.229 | train vs test vectors | same | yes; affects **evaluation only** (TON-IoT 460, Edge-IIoTset 3, Bot-IoT 1 test rows) | no (test set only) | n/a |
| Client partition, labeled/unlabeled split, declared m_k | data.py l.29 | labels of the training split (Dirichlet per class), seed | same | yes / yes, protocol output, excl. (i); m_k public | yes (m_k sets q_k, σ, weights) | parameters public by Prop. 1 |
| Model initialization | train.py l.242 | seed; width = #kept columns | seed; width from U | width: yes / no | yes | n/a |
| SSL step (contrastive / masked reconstruction) | train.py l.96/113, l.255 | U_k and the broadcast model | same | no (U_k only; test B, boundary test) | yes | no (U conditioned; excl. ii) |
| DP-SGD on L_k | train.py l.147/257 | Poisson-sampled L_k | same | yes, **inside DP** | yes | yes (RDP + PRV, per client) |
| Batch-norm statistics | src/model.py | none (Linear and ReLU only) | none | — | — | — |
| Validation-based model selection, threshold tuning | — | none (fixed round 30; argmax) | none | — | — | — |

Row counts (seed 0; other seeds are similar):

| Dataset | Training rows (old fitting set) | Unlabeled ∪U_j (new fitting set) at 5% / 10% / 20% labels |
|---|---|---|
| Edge-IIoTset | 38,320 | 36,403 / 34,488 / 30,656 |
| TON-IoT | 38,262 | 36,348 / 34,436 / 30,608 |
| Bot-IoT | 15,264 | 14,502 / 13,738 / 12,211 |

## 3. Privacy consequence (before v2)
- Medians, means, standard deviations and the kept-column set are deterministic, unprivatized functions of every L_k, and they enter the released model, since every input passes through them.
- Proposition 1's proof treats the inputs of each DP-SGD step as a fixed function of the client's records. Here, the map applied to L_k itself depends on all L_j, outside the accountant.
- DP-SGD post-processing does not repair a dependence that exists **before** the mechanism. The released model is a function of (transform(L), DP-SGD output), and the transform is not DP.

Conclusions:
- The conditional statement of exclusion (ii) was **not true** for the implementation.
- The leak is small in magnitude (aggregate statistics over ~38k rows), but no ε bound covers it, and a small empirical change is not a privacy bound.

## 4. Other setups
- **Setup B** (public-data pretraining, `build_public_private(preprocess="public")`, `public.py` l.85–93): column filter, medians and scaling are fitted on the public pool C only. The tests in `tests/test_preprocessing_privacy.py` vary all private rows and observe unchanged public and test features. **Valid.**
- **Legacy public runs and the public pilot** (`preprocess="legacy"`, the default of `build_public_private`, used by `run_public_pilot.py`): their features come from the train-split transform. They are already outside the guarantee by exclusion (iii); the manuscript now says explicitly that this covers the pilot.
- **Machine-disjoint evaluation** (`experiments/machine_disjoint/run.py: build`): transform fitted on the public partition. **Valid.**

## 5. Evidence (executed 2026-10-30)
- `tests/test_ssl_preprocessing_privacy.py` (9 tests):
  - A: mutating all labeled records leaves U, test features, columns and m_k unchanged; one labeled record moves the old-style transform.
  - B: the fitting function receives exactly ∪U_j.
  - C: test mutation leaves training data unchanged.
  - D: one client's labeled change leaves other clients unchanged.
  - The two modes share the partition.
- `tests/test_privacy_boundary_regression.py` (5 tests): labeled data reach the model only through the DP step and unlabeled data only through the SSL step; step accounting and ε match the RDP recomputation; aggregation sees only state dicts and public weights.
- These are diagnostic checks of data dependence, not a proof. The argument is in `conditional_dp_verdict.md`.
