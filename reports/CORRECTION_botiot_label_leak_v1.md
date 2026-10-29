# CORRECTION PROTOCOL v1: Bot-IoT label leakage (written 2026-10-29, before any corrected run)

**Status:** this is a correction, written *after* the original Bot-IoT results were seen. It was not anticipated by
any original plan. The original pre-declared plans (`reports/PREDECLARED_*.md`) and their decision rules are
not modified. They are re-applied, unchanged, to the corrected Bot-IoT runs.

## 1. Reason
`data_prep/prepare_clean.py` dropped `"subcategory"`, but the Bot-IoT header spells it `subcategory ` (trailing
space), so the attack subcategory, a deterministic copy of the label, was an input feature. It also entered the
exact-duplicate key, so deduplication, conflicting-label removal, class balancing, the train/test split,
column selection and all downstream partitions were computed on contaminated data. Found during the
machine-disjoint feasibility audit (`reports/machine_disjoint/CRITICAL_botiot_label_leak.md`).

## 2. Fix (earliest affected stage)
Header names are stripped of surrounding whitespace before any processing. A guard (`assert_no_target_columns`)
rejects any feature whose normalized name (strip, lower case) matches a target column of its dataset:
- Bot-IoT: attack, category, subcategory
- TON-IoT: label, type
- Edge-IIoTset: Attack_label, Attack_type

Bot-IoT is rebuilt from the raw CSVs (`prepare_clean.py --dataset botiot`). Nothing is reused from the old `data_clean/botiot`.

## 3. Scope check of the other datasets
The fixed script regenerates TON-IoT and Edge-IIoTset byte-identically: all 18 data files plus the cleaning reports. Their headers contain no padded target column. Their experiments are **not affected** and are not rerun.

## 4. Column audit policy (Bot-IoT)
After the rebuild, every candidate feature is scanned for value purity and single-feature AUC.
- Any other column that is target-derived by definition is removed under the same rule.
- `seq` (Argus flow-record sequence number) is a legitimate flow attribute in the dataset authors' own feature selection. It may, however, act as a capture-order proxy. It is kept in all corrected experiments, so the feature set differs from the original only by the leaked column. Its effect is quantified by a centralized sensitivity diagnostic and reported as a limitation. No experiment is selected on that basis.

## 5. Affected experiments: all Bot-IoT runs, rerun with identical code, seeds and settings
Old outputs are moved, not deleted, to `archive/botiot_leaky/`; they are also kept at tag `submission-candidate-2026-10-29`. Corrected outputs are written to the original paths, so every evaluator and table script runs unchanged.

| Experiment | Command (Bot-IoT only) | Old runs |
|---|---|---|
| Main grid lf 0.2 (centralized, FedAvg, FedProx, DP, Fed-CSSL) | `run_grid.py --datasets botiot --seeds 0-9` | 160 |
| Follow-up lf 0.05/0.1 + warm-ups 5/10 | `run_followup.sh` loop with `--datasets botiot` | 100 (+30 shared) |
| Confirmatory 30 seeds (lf 0.05, fedavg_dp vs fed_cssl_dp w5) | `run_grid.py --datasets botiot --seeds 100-129 --label-frac 0.05 --methods fedavg_dp fed_cssl_dp --warmups 5` | 60 |
| Masked-feature reconstruction (exploratory) | `run_grid.py --datasets botiot --seeds 0-9 --methods fed_mfr_dp --warmups none,5` | 20 |
| Linear probe (exploratory) | `run_linear_probe.py` | 20 |
| Public pretraining, random pools, legacy + corrected preprocessing | `run_public_confirm.py --preprocess legacy` / `public` | 100 + 120 |
| Public pretraining, source-IP pools, legacy + corrected | `run_public_srcip.py --preprocess legacy` / `public` | 60 + 60 |
| Operational re-executions (Table 11 inputs) | `scripts/regenerate_table10.py` | 80 |
| Machine-disjoint Bot-IoT (protocol v1, splits regenerated on corrected data by the same rule) | `experiments/machine_disjoint/split.py`; `run.py` | 120 |
| Costs (feature count changes the model size) | `scripts/measure_costs.py` | — |

Hard-coded Bot-IoT feature counts (20) in `analyze_corrected.py` and `scripts/measure_costs.py` are replaced by values read from the data.

## 6. Re-analysis
All original families are recomputed with the corrected Bot-IoT values, with the same tests and the same Holm families (48, 3+3, 14, 12):
- `evaluate_followup.py`
- `evaluate_confirmatory.py`
- `evaluate_public_confirm.py` (legacy and v2)
- `evaluate_public_srcip.py` (legacy and v2)
- `analyze_corrected.py`, `analyze_exploratory.py`, `summarize.py`

Every decision whose status changes is reported. Old results are not retained selectively.

## 7. Expected impact (stated before the runs)
A centralized diagnostic on the old split shows Bot-IoT remains near-separable without the column (gradient boosting AUC 0.99998, logistic regression 0.995). We therefore expect:
- small AUC drops for strong models;
- possibly larger drops for DP models and for F1/precision;
- possible changes in decisions that hinge on small Bot-IoT differences.

The direction of any Bot-IoT decision change is not predicted.

## 8. Manuscript
The leak and its correction are stated explicitly, in the leakage-audit section and in a correction note. Corrected Bot-IoT values replace the old ones in every table, figure and claim. The old values are summarised in a comparison table in the appendix, so nothing is silently replaced.
