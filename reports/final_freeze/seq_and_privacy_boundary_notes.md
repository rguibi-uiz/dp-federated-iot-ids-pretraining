# Freeze-round verification notes (2026-10-31)

## Bot-IoT `seq`
§4.2 states five things, each checked against `reports/final_privacy_audit/botiot_seq_audit.md` and `results/botiot_seq_ablation/`:
1. **What `seq` is:** "Argus sequence number", in the authors' ten selected features. Verified against the dataset paper (arXiv 1811.00701v1).
2. **Not label-derived:** value purity 0.980.
3. **Correlation with attack traffic:** much higher during attacks, with within-attacker-host single-feature AUC 0.87–0.88 (0.866–0.885).
4. **Centralized ablation:** < 0.0001 AUC.
5. **Exploratory federated ablation:** FedAvg+DP, 20% labels, 10 seeds; −0.020 AUC (also −0.018 PR-AUC and −0.023 F1, reported in the audit). It is labeled exploratory.

The feature is retained as fixed in protocol v1, and absolute Bot-IoT results are "read as optimistic". The paper does not claim the feature is harmless. **Narrow limitation preserved; no change needed.**

## Privacy boundary (Setup A / Setup B)
Re-read Section 3, exclusions (i)–(iv), §4.1, §4.3 and Figure 1 against `fedcssl/data.py`, `fedcssl/public.py` and `fedcssl/train.py`. Consistent:
- **Setup A:** preprocessing on ∪U_j; the guarantee covers the labeled pools only, conditional on all unlabeled pools; unlabeled pools are unprotected.
- **Setup B:** preprocessing and initialization on C; the guarantee covers private records of the cleaned benchmark.
- **Both:** add/remove adjacency; public m_k; Poisson sampling; per-sample clipping; noise on empty batches; persistent accountants; adaptive composition over the full server transcript.
- **Excluded:** raw-data construction (i); secure_mode off, hence no implementation-level hardening (iv).

The new tests A–E and the existing DP tests pass in this round. **No change needed.**
