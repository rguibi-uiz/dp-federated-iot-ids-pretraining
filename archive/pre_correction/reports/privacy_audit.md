# Privacy audit (2026-10-27)

Scope: every access to private records in `data_prep/prepare_clean.py`, `fedcssl/data.py`,
`fedcssl/public.py`, `fedcssl/train.py`, and the runners. The Opacus 1.5.4 internals relied on
were read in the installed source (`privacy_engine.py`, `optimizers/optimizer.py`,
`accountants/rdp.py`, `accountants/prv.py`).

## 1. Data categories

| Symbol | Records | Where |
|---|---|---|
| A | Raw IoT records (CSV releases) | `fed_cssl_dp/data/...` |
| B | Cleaned benchmark (encoded, deduplicated, ambiguous rows dropped, balanced, 80/20 split) | `data_clean/<ds>/Xraw_*`, `X_*` |
| C | Public pool (subset of B-train: random rows, or whole source IPs) | `build_public_private` |
| D | Private client datasets D_1..D_10 (B-train minus C, Dirichlet partition) | `build_public_private` / `build_clients` |
| E | Held-out test set (B-test) | `data_clean/<ds>/X_test` |

## 2. Operations that touch private records (D), and what they mean for the guarantee

| # | Operation | Records used | Covered by DP? | Verdict |
|---|---|---|---|---|
| 1 | Categorical encoding (`cat.codes` over the whole file) | A (all) | No | Benchmark construction (before D is defined) |
| 2 | Exact deduplication, ambiguous-row removal | A (all) | No | Benchmark construction |
| 3 | Class balancing by undersampling, 80/20 split | B (all) | No | Benchmark construction |
| 4 | Column selection (>50% missing, constant) | **B-train incl. D** | No | **Leak in `preprocess="legacy"`**; fitted on C only in `preprocess="public"` |
| 5 | Median imputation | **B-train incl. D** | No | **Leak in legacy** (Edge-IIoTset: 10.7% of rows imputed; TON-IoT, Bot-IoT: only all-missing columns, which are dropped); C only in `public` |
| 6 | Standardization | legacy: re-standardized on C (affine, so equivalent to C-only scaling of the selected, imputed columns); public: C only | n/a | OK in both modes |
| 7 | Public pool choice, random mode | data-independent permutation | n/a | OK |
| 8 | Public pool choice, source-IP mode | class counts of all B-train (incl. D) to satisfy the class-share band | No | Benchmark construction, documented |
| 9 | Client partition (Dirichlet on labels) | labels of D | No | Simulation of the federation; the guarantee is per fixed client dataset |
| 10 | σ calibration (`calibrate_sigma`) | client sizes n_k | No | Assumption: client dataset sizes are public (standard in DP-SGD with a fixed sampling rate) |
| 11 | Public supervised / contrastive pretraining | C only | n/a | OK (`pretrain_public(public, ...)` receives only C; regression-tested) |
| 12 | Contrastive pretraining on unlabeled pools (setup A) | U_k ⊂ D_k, disjoint from L_k | **No** | Conditional guarantee for L_k only; U_k unprotected |
| 13 | DP-SGD local updates | L_k (setup A) / D_k (setup B) | Yes | Opacus Poisson sampling, per-sample clipping C = 1, noise σC |
| 14 | Proximal pull, Adam moments, weight decay | noisy gradients and current weights | post-processing | OK |
| 15 | FedAvg aggregation, broadcast | client updates | post-processing | OK |
| 16 | Model release | fixed final round (30) | n/a | OK, no data-dependent selection |
| 17 | Per-round test evaluation | E only | n/a | Logged only, never used for selection |

## 3. DP-SGD implementation checks

- `make_private` is called with Opacus defaults `poisson_sampling=True`, `clipping="flat"`; `noise_multiplier`
  and `max_grad_norm` are passed explicitly (regression-tested by intercepting the call).
- Sampling rate: `DPDataLoader.sample_rate = 1/len(loader) = 1/ceil(n_k/64)`. The accountants are
  stepped with exactly this value (`loader.sample_rate`).
- Steps: one accountant step per executed noisy step. The loop calls `opt.pre_step()` (clip, noise,
  scale), then the base optimizer. Per-client steps are logged (`dp_steps`) and equal
  `rounds_selected × ceil(n_k/64)` (regression-tested).
- Persistence: one RDP and one PRV accountant per client for the whole run, created before round 1.
- Empty Poisson batches: in Opacus 1.5.4 `pre_step` returns without adding noise when no per-sample
  gradients exist. With our code an empty batch would in fact raise an error, and none occurred. The
  probability of an empty batch is (1 − q_k)^{n_k} ≤ 2^{-65} < 3·10^{-20} per step for every n_k > 64
  (and 0 for n_k ≤ 64, where q_k = 1). Over at most 10^4 steps this adds < 10^{-15} to δ, which is
  declared in the privacy proposition.
- Floating-point: `secure_mode=False` (standard pseudo-random Gaussian noise). Floating-point attacks on
  noise generation are not addressed; declared as a limitation.
- Accountants: RDP uses Opacus' Poisson-subsampled Gaussian RDP bound and the Balle et al. (2020)
  conversion over the default order grid; PRV reports `eps_upper` with eps_error = 0.01. **Both are
  numerical upper bounds, not exact privacy losses.** The manuscript wording "exact" must be removed.
- Calibration: σ is found by bisection so that the worst-case client's RDP ε ≤ target; stored runs
  reach 3.00 / 8.00 (RDP), PRV slightly lower.

## 4. Findings

1. **INVALID claim (fixed by re-execution):** "end-to-end DP for the private clients" in the
   public-pretraining experiments as originally run. Column selection and median imputation were
   fitted on data including private records (operations 4–5). Fix: `preprocess="public"` and the
   corrected re-execution `outputs_public_*_v2` (plan R1/R2).
2. **Scope narrowing (documented):** the guarantee is over the *cleaned benchmark* (B) with a fixed
   public/private assignment and client partition, not over raw records (A). Operations 1–3, 8 and 9
   depend on all records and are treated as benchmark construction. Changing one raw record could
   change which duplicate is kept, the class balancing and the source-IP pool. This is not covered.
3. **Assumption (documented):** client dataset sizes, and hence sampling rates and σ, are public.
4. **Conditional guarantee only in setup A**, as already stated in the manuscript.
5. "Exact" privacy accounting → "numerical upper bounds".
