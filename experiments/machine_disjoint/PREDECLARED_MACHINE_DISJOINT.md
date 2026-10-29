# PRE-DECLARED PLAN: machine-disjoint (source-IPv4-disjoint) evaluation, protocol machine-disjoint-v1

Written and committed on 2026-10-29, **before any main run**. Only a 2-round smoke run (TON-IoT split 0, seed 0, not a result) has been executed. No test metric of any main configuration has been seen.

## 1. Research question
RQ4: When all evaluation traffic comes from source hosts absent from both training stages
(M_public ∩ M_private = M_public ∩ M_test = M_private ∩ M_test = ∅, hosts = source IPv4 addresses), does public supervised pretraining add predictive value over (a) DP federated training from scratch and (b) the public-only model?

## 2. Hypotheses (two-sided; no direction is favoured)
- H_init: AUC(Public+DP) − AUC(DP scratch) ≠ 0 (Δ_init).
- H_private: AUC(Public+DP) − AUC(Public-only) ≠ 0 (Δ_private).
- Reference (descriptive): AUC(non-private FedAvg) − AUC(DP scratch).

## 3. Datasets and splits
Feasibility: `reports/machine_disjoint/feasibility_audit.md`. TON-IoT (primary): 3 outer splits. Bot-IoT (secondary): 4 outer splits, with the label-leaking column `subcategory ` removed. Edge-IIoTset: not feasible, not run. The split rules, manifest and realized counts are in `reports/machine_disjoint/split_design.md` and `split_manifest.json`, and are frozen.

## 4. Methods (existing code, unchanged)
Model `FedCSSLModel` (128/64), FedAvg, 10 private clients, Dirichlet α = 0.5 over the private partition (`dirichlet_partition`, min size 200), 30 rounds, 6 clients per round, batch 64, 1 local epoch, Adam lr 1e-3, weight decay 1e-5, round 30 released.
- **public_only**: supervised pretraining on the public partition (20 epochs, `pretrain_public(..., "sup")`), no private training.
- **scratch_eps{3,8}**: random init, federated DP-SGD.
- **pub_sup_eps{3,8}**: init from the public model, federated DP-SGD.
- **fedavg**: random init, federated, no DP (non-private reference).

Data access differs by design: public_only uses the public partition only; the scratch and fedavg methods use the private partition only; pub_sup uses both.

## 5. Privacy configuration
DP-SGD as in Proposition 1: Poisson sampling at q_k = 1/⌈m_k/64⌉ with declared size m_k, clipping C = 1, Gaussian noise σ, noised empty batches, persistent per-client RDP and PRV accountants, data-independent client schedule, aggregation weights m_k. σ is recalibrated by bisection for every (split, seed, ε) so the worst-case client RDP bound ≤ target; δ = 1e-5. **Sampling mode: `HP["exact_steps"] = True`** (exactly ⌈m_k/64⌉ steps per epoch, integer arithmetic) for every DP method in this experiment. The paper's historical runs are unaffected.

## 6. Seeds
Training seeds 500–504 for every split, the same seed for all methods. A seed fixes the Dirichlet client partition, initialization, public pretraining and DP sampling, so the methods are paired within (split, seed). 7 splits × 5 seeds × 6 configurations = 210 runs.

## 7. Metrics
Primary: ROC-AUC on the test partition, final round. Secondary: PR-AUC, F1, precision, recall, FPR at the argmax rule, TPR at FPR ≤ 1%, confusion matrix, and per-test-group FPR (benign rows) and recall (attack rows). All are at the observed test class shares. No simulated prevalence analysis.

## 8. Analysis and decision rules (`experiments/machine_disjoint/analyze.py`, committed with this plan)
- **The unit of inference is the outer split.** For each split, average the seed-paired differences over the 5 seeds to get the split mean Δ̄_k. Seeds are not treated as independent samples of unseen hosts.
- For each (dataset, ε, comparison):
  - **POSITIVE** if Δ̄_k > 0 in every split and mean_k Δ̄_k ≥ +0.01.
  - **NEGATIVE** if Δ̄_k < 0 in every split and mean_k Δ̄_k ≤ −0.01.
  - Otherwise **NOT ESTABLISHED**. This never means "equivalent".
- With K = 3 or 4 splits, no significance test is used for decisions. Hence no multiplicity correction is applied, and no p-values are claimed. A t-interval over split means (df = K−1) and the seed-level range are reported as descriptive statistics only.
- **Primary result:** TON-IoT at ε = 3, outcome label from (Δ_init, Δ_private) decisions:
  - A: both POSITIVE.
  - B: only Δ_init POSITIVE.
  - C: only Δ_private POSITIVE.
  - D: both NEGATIVE.
  - Otherwise: no consistent difference.
- **Secondary:** TON-IoT ε = 8; Bot-IoT ε = 3 and 8; the non-private reference. If every method has mean AUC < 0.7 on a dataset, this is reported as outcome E (generalization failure) in addition.

## 9. Failure conditions
- A crashed run is re-run once with the identical configuration, and both attempts are logged. If it fails again, the analysis reports it as failed, and the affected comparison is NOT ESTABLISHED.
- No run is discarded.
- Splits are not regenerated after this commit. A protocol change after this commit would be a versioned amendment, stating whether results had been seen.

## 10. Reproducibility
```
python experiments/machine_disjoint/feasibility.py      # Stage 1 (needs FEDCSSL_RAW_ROOT)
python experiments/machine_disjoint/split.py            # manifest (deterministic)
python experiments/machine_disjoint/duplicate_audit.py
python -m pytest tests/machine_disjoint
python experiments/machine_disjoint/run.py --workers 16
python experiments/machine_disjoint/analyze.py
```
Outputs: `results/machine_disjoint/runs/` (JSON + NPZ scores/decisions per run), `summary.json`, `runs.csv`, `per_group.csv`, `reports/machine_disjoint/results_tables.md`.

## 11. Manuscript rule
The results enter the paper only if the evaluation is valid (disjointness tests pass, class coverage holds, DP budgets are valid) and interpretable. They enter whichever outcome is observed, without editing the decision rules above.
