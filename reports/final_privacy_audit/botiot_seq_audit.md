# Bot-IoT `seq` audit (final audit, 2026-10-30)

Scripts:
- `experiments/botiot_seq_audit.py` → `botiot_seq_audit.json`
- `experiments/botiot_seq_federated_ablation.py` → `results/botiot_seq_ablation/`
- `experiments/botiot_column_audit.py` (correction v1) → `reports/botiot_column_audit.json`

## 1. Semantics (evidence, not assumption)
- **What the documentation says** (verified 2026-10-30 against the arXiv version of the Bot-IoT paper, 1811.00701v1, HTML rendering; the journal version was not checked):
  - Table 2 describes `seq` only as "Argus sequence number".
  - §7.2.4 lists the final 10 best features as "seq, stddev, N_IN_Conn_P_SrcIP, min, state_number, mean, N_IN_Conn_P_DstIP, drate, srate, max".
  - No more detailed definition is given, and we do not claim one.
- **It is not record order.** In the raw files, Spearman correlation with `stime` is −0.11 to 0.32, and with `pkSeqID` −0.34 to 0.32 (five files: data_1–3, 73, 74). Values repeat heavily: 26–32% unique per 10⁶ rows, with maxima 262k–327k per file. It is not a simple capture-order index.
- **It tracks attack activity.**
  - Raw files: median benign vs attack 5,623 vs 81,682 (data_1); 670 vs 125,004 (data_73).
  - Cleaned benchmark: benign quartiles 715 / 7,824 / 33,010 against attack 65,519 / 136,768 / 204,391. Single-feature AUC 0.889.
- **It is not merely host identity.** Within each of the four attacker hosts (`192.168.100.147`–`.150`, ~600 benign and ~2,400 attack rows each), `seq` alone separates attack from benign with AUC 0.866–0.885.
- **Not target-derived:** no value maps to a single class (value purity 0.980, against 1.000 for the removed `subcategory `).
- **Interpretation:** `seq` encodes capture context (Argus counter state during high-volume attack periods) rather than the label. It is a plausible **shortcut feature** of the Bot-IoT testbed, not a leak by definition.

## 2. Existing centralized ablation (correction v1)
Same cleaned split (seed 42, 15,264 / 3,815 rows), the same train-fitted median imputation, `HistGradientBoostingClassifier(random_state=0)` and a standardized logistic regression, evaluated by test AUC:

| Model | With seq | Without |
|---|---|---|
| Gradient boosting | 0.999999 | 0.99996 (Δ < 0.0001) |
| Logistic regression | 0.996 | 0.986 (Δ −0.010) |

The comparison is valid as stated, but it does not represent the paper's private models.

## 3. Federated DP ablation (new; **exploratory**, not pre-declared)
FedAvg+DP, 20% labels, σ = 1, seeds 0–9, unlabeled-pool preprocessing (correction v2), with the same partition. Only the column set differs (19 vs 18 features). ε is identical (25.87).

| Metric (mean over 10 seeds) | With seq | Without seq | Paired Δ (sd) |
|---|---|---|---|
| ROC-AUC | 0.9878 | 0.9675 | −0.0203 (0.0053) |
| PR-AUC | 0.9879 | 0.9700 | −0.0179 (0.0031) |
| F1 | 0.9501 | 0.9271 | −0.0230 (0.0258) |
| Recall | 0.9601 | 0.9295 | −0.0307 |
| FPR | 0.0610 | 0.0754 | +0.0144 |

The private models rely on `seq` noticeably more than a centralized booster does.

## 4. Decision
- `seq` is **kept**, as fixed by correction protocol v1 before its reruns. It is not target-derived, and it is part of the dataset authors' feature selection. Removing it now, after seeing results, would be a post-hoc feature choice.
- The manuscript replaces "removing it changes a centralized gradient-boosting AUC by less than 0.0001, so we keep it" with a disclosure of both ablations. It states that part of the private Bot-IoT performance may rest on this capture-context variable, adds the corresponding limitation, and labels the federated ablation exploratory.
- **What the correction v1 claims rest on:** Bot-IoT comparisons are paired, so both arms use `seq`. The paper's Bot-IoT conclusions are relative and fairly compared, but absolute Bot-IoT performance should be read as optimistic.
