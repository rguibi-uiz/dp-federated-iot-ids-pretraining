# Data pipeline audit (order of operations, verified in code)

| # | Operation | Code | Records used | Inside the DP guarantee? |
|---|---|---|---|---|
| 1 | Load raw release, drop identifiers and label-like columns, keep source IP aside | `prepare_clean.py: load_raw, strip_columns` | all raw | no: benchmark construction |
| 2 | Encode (numeric conversion; category codes over the whole file; "-" kept as a category) | `encode` | all | no: benchmark construction |
| 3 | Exact deduplication on features + label; drop feature vectors with both labels | `deduplicate` | all | no: benchmark construction |
| 4 | Class balancing by undersampling | `balance` | all | no: benchmark construction |
| 5 | 80/20 stratified train/test split | `train_test_split` | all | no: benchmark construction |
| 6 | Column selection, median imputation, scaling fitted on the training split; re-deduplication; test rows colliding after imputation removed | `select_columns_train_only`, `fit_transform_train_only` | training split | used by setup A only; setup B refits on C |
| 7 | Public/private split: random rows, or whole source IPs chosen with class counts of the training split | `split_public_private`, `srcip_public` | training labels and IPs | no: benchmark construction |
| 8 | Setup B preprocessing: column selection (>50% missing, constant), medians, mean/std fitted on C only, applied to C, D and test | `fit_public_preprocessing` | C only | yes (no private input); regression-tested |
| 9 | Client partition (Dirichlet on labels), declared sizes m_k | `dirichlet_partition`, `"m"` | labels of D | no: benchmark construction |
| 10 | Public pretraining | `pretrain_public(public, ...)` | C only | yes; regression-tested |
| 11 | DP federated training | `run_federated` | D_k via DP-SGD only | yes (Proposition 1) |
| 12 | Evaluation | `evaluate` on the test set, final round only, fixed threshold | test | no selection on test data |

Leakage checks reproduced: TON-IoT exact overlap 55.9% under the original preprocessing (definition: identical
final float32 feature vector; `reports/data_cleaning_toniot.json`); 0% after cleaning on final and pre-imputation
features (`tests/test_no_train_test_overlap.py`). Deduplication precedes the split, and the public/private split only
partitions the (deduplicated) training split, so it cannot reintroduce train/test duplicates. No hyperparameter,
threshold or checkpoint is selected on test data.

Private-data dependencies that remain, all before D is defined: steps 1–5, 7 (class counts for source-IP pools)
and 9. They are listed as exclusions in Proposition 1.
