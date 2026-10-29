# CRITICAL: label leakage in the Bot-IoT feature set (found 2026-10-29, during the machine-disjoint feasibility audit)

`data_prep/prepare_clean.py` drops `"subcategory"` for Bot-IoT, but the raw CSV header is `subcategory ` (trailing space), so the
column is not dropped. It is listed in `data_clean/botiot/raw_columns.json`, survives column selection, and is therefore an
input feature of every Bot-IoT model in the manuscript (data_clean features and public-only preprocessing alike).

Evidence (`data_clean/botiot/Xraw_train.npy`, 15,264 rows): the encoded `subcategory ` value is 2.0 for every benign row and
one of {0, 3, 4, 5, 6} for every attack row (value purity 1.000; single-feature AUC 0.9987 as an ordinal code).
No other feature in Bot-IoT, TON-IoT or Edge-IIoTset has value purity 1.0 (highest otherwise: Bot-IoT `seq` 0.980,
which is a legitimate flow attribute).

Consequence: all Bot-IoT numbers in the submission candidate (main grid, public-pretraining tables, operational table,
statements that Bot-IoT is "much easier") were computed with the label available as a feature. TON-IoT and Edge-IIoTset
results are not affected.

Nothing in the original results, tables or manuscript has been changed. The machine-disjoint experiment excludes this
column for Bot-IoT. Re-running the original Bot-IoT experiments (or removing Bot-IoT from the paper) needs the authors'
decision.

## Size of the effect (centralized diagnostic, original random split)
`experiments/machine_disjoint/leak_diagnostic.py` → `results/machine_disjoint/botiot_leak_diagnostic.json`
(train-fitted median imputation; not a federated or DP model).

| Model | AUC with `subcategory ` | AUC without | F1 with | F1 without |
|---|---|---|---|---|
| Gradient boosting | 1.0000 | 0.99998 | 0.9997 | 0.9976 |
| Logistic regression | 0.9990 | 0.9951 | 0.9992 | 0.9706 |

Without the leaking column, Bot-IoT remains almost perfectly separable, so the paper's qualitative statement that Bot-IoT is much easier is unlikely to reverse. The exact numbers, however, especially for the noisier DP models and the operational precision at 1% prevalence, cannot be assumed unchanged. They require re-running the Bot-IoT configurations with the column removed.
