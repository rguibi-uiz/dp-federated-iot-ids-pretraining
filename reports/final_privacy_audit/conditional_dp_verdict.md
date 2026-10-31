# Conditional-DP verdict (final privacy audit, 2026-10-30)

## Question A: public-pretraining pipeline (Setup B). **VALIDATED (with the stated restrictions)**
- All quantities the mechanism uses besides D_k are functions of public data or of the protocol:
  - preprocessing fitted on C (`public.py` l.85–93);
  - public initialization pretrained on C;
  - m_k, schedule, σ, hyperparameters.
- `tests/test_preprocessing_privacy.py` varies every private row and observes unchanged public and test features.
- Accounting reconciliation recomputes all per-client budgets exactly (`scripts/reconcile_accounting.py`, re-executed in this audit; see the final report).
- Proposition 1 applies as written.
- Restrictions (unchanged): exclusions (i), (iii) and (iv) of Section 3. Exclusion (iii) also covers the public pilot, which used the original preprocessing.

## Question B: self-supervised pipeline (Setup A)
- **Before correction v2: INVALID as stated.** The preprocessing transform was fitted on the whole training split, all L_k included, outside DP (`preprocessing_dataflow.md`). The claimed guarantee "for the labeled pool, conditional on U_k" did not hold, because the transform depended on L_k.
- **After correction v2: CORRECTED AND VALIDATED** (conditional guarantee).

### Formal statement (Setup A, after correction v2)
**Setting:**
- Fix the cleaned benchmark protocol (exclusion i).
- For client k, the training records are split by the protocol into a labeled pool L_k (protected) and a disjoint unlabeled pool U_k.

**Public or conditioned information Π:**
- the protocol and its outputs other than L_k: all unlabeled pools U_1, …, U_K; the labeled pools L_j for j ≠ k; the test set;
- the declared sizes m_1, …, m_K;
- the preprocessing transform T = fit(∪_j U_j) (column filter, medians, means, standard deviations);
- the client-selection schedule, all hyperparameters, σ = 1 in this grid (or σ calibrated from {m_j} and the schedule), the seeds;
- the initialization (a function of the seed and of the input width of T).

**Protected unit:** one record of L_k. **Adjacency:** L_k ≃ L_k' if one is obtained from the other by adding or removing one record (in the benchmark's feature space). Every other component of Π is held fixed; m_k is a declared, public size and does not change.

**Mechanism:** the server transcript, i.e. the schedule and, in every round, every returned local model, every broadcast model and the final model. Each local update of a selected client k consists of:
1. the self-supervised step on T(U_k), starting from the broadcast model;
2. DP-SGD on T(L_k): Poisson sampling at q_k = 1/⌈m_k/64⌉, ⌊1/q_k⌋ steps per epoch (historical mode), per-sample clipping C = 1, Gaussian noise σC on every step including empty batches, persistent per-client RDP and PRV accountants.

**Claim:** conditional on Π, the transcript is (ε_k, δ)-DP with respect to L_k ≃ L_k', with δ = 10⁻⁵ and ε_k the RDP→(ε,δ) conversion of s_k subsampled Gaussian steps (rate q_k, noise σ). Here s_k = (rounds in which k is selected) × (local epochs) × ⌊1/q_k⌋. The federation-level record guarantee for labeled records is max_k ε_k.

**Proof:**
- T does not depend on L_k: it is fitted on ∪U_j, which is held fixed. This is verified by tests A, B and D.
- The initialization depends only on the seed and the width of T.
- In each round, the self-supervised step is a randomized function of U_k (fixed) and of the broadcast model (part of the transcript), so it is adaptive post-processing with respect to L_k.
- Each DP-SGD step applied to T(L_k) is a Poisson-subsampled Gaussian mechanism with sensitivity C under add/remove adjacency. The clipping is per sample, so this holds for any fixed T.
- Steps compose adaptively in RDP. Other clients' updates depend on L_k only through the transcript. FedAvg with public weights m_j/Σm is post-processing.
- The remainder is identical to the proof of Proposition 1.

**Not vacuous:** L_k can vary by any record and any number of add/remove steps, by group privacy. Only the unlabeled pools, the other clients' labeled pools and the protocol outputs are conditioned on.

**Exclusions:**
- (i) Benchmark construction: encoding, deduplication, balancing, the train/test split, the client partition and the labeled/unlabeled assignment all depend on all records. The guarantee concerns which records a labeled pool contains given the protocol, not raw traffic.
- (ii) The unlabeled pools receive **no** guarantee.
- (iii) The legacy-preprocessing public runs and the pilot.
- (iv) Implementation-level attacks on the sampler (Opacus secure_mode off), malicious server, collusion.
- In addition, ε in this grid is weak (σ = 1: per-run worst-case ε ≈ 15–34 at 20% labels and ≈ 20–36 at 5–10% labels, from the stored runs). The self-supervised experiments compare utility under DP noise; they do not demonstrate a strong privacy level.

### Final verdict
| Pipeline | Verdict |
|---|---|
| Setup B (public pretraining, corrected preprocessing) | VALIDATED (restrictions i, iii, iv) |
| Setup A (self-supervised) as implemented up to `874ca7e` | INVALID as stated (preprocessing used L_k outside DP) |
| Setup A after correction v2 (unlabeled-pool preprocessing, all affected runs re-executed) | CORRECTED AND VALIDATED (conditional on the unlabeled pools; exclusions i–iv) |
| Machine-disjoint evaluation | VALIDATED (transform fitted on the public partition; exact-step mode) |
