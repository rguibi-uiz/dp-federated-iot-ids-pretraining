# Leakage audit

## Exact train/test overlap (reproduced)
Definition: a test row whose final model-input feature vector (float32, after the original preprocessing)
is byte-identical to a training row. Original processed splits: TON-IoT 11,177 / 20,000 = **55.9%**;
Edge-IIoTset 2.3%; Bot-IoT 0.0% (`reports/data_cleaning_<ds>.json`, `legacy` field). The 80% figure
mentioned in an earlier review used 6-decimal rounding and is superseded. After cleaning: 0% on final features
and on pre-imputation features (`tests/test_no_train_test_overlap.py`).

## Near duplicates (TON-IoT)
Nearest-neighbour distance from 5,000 random test rows to the training set, on the final standardized
features (35), with the scaler fitted on training data only: median 1.2·10⁻⁷; 90.3% below 10⁻³; 96.2% below
10⁻². Pairs differ almost only in `duration` (microseconds). Reported in the manuscript.

## Preprocessing leakage into the public-data experiments
See `privacy_audit.md`: column selection and median imputation used private records; corrected by
`preprocess="public"` and re-executed (R1/R2). Feature sets change (e.g. Edge-IIoTset source-IP pool 29 → 16).

## Other checks
- Identifiers (IPs, ports, timestamps, MAC/flow IDs) are removed from features; source IPs are kept only as
  group labels (`g_*.npy`) and never enter the model (feature lists in `data_cleaning_<ds>.json`).
- Class balancing happens before the train/test split (test sets are balanced); low-prevalence behaviour is
  assessed by subsampling the test attacks (`realistic_ids_evaluation.md`).
