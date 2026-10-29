# Machine-disjoint evaluation: privacy verification

Protected unit: one record of one private client's partition (add/remove adjacency; declared sizes m_k public), as in Proposition 1. δ = 1e-5.

## Correspondence with Proposition 1

| # | Assumption | Status in this experiment | Evidence |
|---|---|---|---|
| 1 | Public declared client sizes | `m = len(partition)`, fixed by the protocol before training | `run.py: build`; test `test_no_identifier_or_label_columns_in_features` (Σ m = private rows) |
| 2 | Mechanism parameters functions of m_k only | q = 1/⌈m/64⌉, steps, gradient scale, σ, weights unchanged code (`fedcssl/train.py`) | unchanged code path |
| 3 | Poisson sampling | Opacus `DPDataLoader` (UniformWithReplacementSampler) | unchanged |
| 4–5 | Clipping C = 1, Gaussian noise | unchanged | — |
| 6 | Empty batches noised | unchanged | `tests/scientific_validation/test_privacy_mechanism.py` |
| 7–8 | Persistent accountants, complete step accounting | per-client RDP + PRV over all 30 rounds | test `test_dp_runs_exact_steps_and_budget`: executed steps = rounds selected × ⌈m/64⌉ for all 1,400 client logs |
| 9 | Data-independent client selection | schedule from Python RNG, drawn before training | unchanged |
| 10 | Fixed aggregation weights m_k | unchanged | — |
| 11 | Adaptive composition / max over clients | unchanged | — |
| 12 | Public-only preprocessing | column filter, medians, scaling fitted on the public partition | test `test_preprocessing_ignores_private_and_test_rows` |
| 13 | Disjoint private client partitions | Dirichlet partition of the private partition | unchanged |

**Sampling mode:** `HP["exact_steps"] = True` for every DP run, as pre-declared. Calibration and execution use the same ⌈m/64⌉ steps, so no client falls below or above the counted steps.

## Accountant results (all 140 DP runs, 1,400 client logs)

| Dataset | Target ε | Runs | σ range | Worst-client RDP ε (max) | Worst-client PRV ε (max) | m_k range | Rounds selected |
|---|---|---|---|---|---|---|---|
| TON-IoT | 3 | 30 | 1.738–3.472 | 3.000 | 2.759 | 213–10,264 | 11–24 |
| TON-IoT | 8 | 30 | 0.968–1.640 | 8.000 | 7.329 | 213–10,264 | 11–24 |
| Bot-IoT | 3 | 40 | 2.528–3.783 | 3.000 | 2.759 | 208–3,401 | 11–24 |
| Bot-IoT | 8 | 40 | 1.270–1.764 | 8.000 | 7.335 | 208–3,401 | 11–24 |

Every worst-case RDP bound is ≤ the target (bisection stops within 1e-9 below it). PRV is always lower. σ was recalibrated per (split, seed, ε) and not reused from the paper. Per-client values are stored in each run JSON (`clients`).

## Outside the guarantee
- Benchmark construction (`prepare_clean.py`: global deduplication, conflicting-label removal, class balancing).
- Restricting to IPv4 sources.
- The label-aware assignment of source hosts to partitions (per-group class counts).
- Public-partition data (public by assumption).
- Same threat model as the paper: honest-but-curious server, no collusion, Opacus secure_mode off.

The guarantee is therefore for private records of the cleaned, partitioned benchmark, not for raw traffic.
