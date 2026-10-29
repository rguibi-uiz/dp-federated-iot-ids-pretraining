# improved_fed_cssl_dp

Improved experimental version of **Fed-CSSL-DP** (federated contrastive self-supervised
learning with differentially private fine-tuning for IoT intrusion detection).

The original project, its outputs and manuscripts are kept separately and untouched. This repo
re-runs the study on cleaned data and fixed experiments.

## Why this version exists

IEEE Access rejected the paper (Access-2026-29864). Issues raised by the reviewers or found in the 2026-10-26 audit:

| # | Issue | Plan |
|---|---|---|
| 1 | TON-IoT test rows duplicated in training (56% exact) | `data_prep/prepare_clean.py`: deduplicate before the split |
| 2 | FedProx+DP identical to FedAvg+DP (prox step once per round, lr·μ = 1e-5) | apply prox after each DP step, sweep μ |
| 3 | Pretraining and DP fine-tuning use the same records, so the conditional DP claim fails | disjoint unlabeled / labeled pools |
| 4 | No end-to-end DP (editor's main objection) | add a variant with a per-sample SSL loss (masked reconstruction) trained with DP-SGD in both stages |
| 5 | MIA attacks only the averaged model, with one weak attack | attack per-client updates over rounds, add shadow-model / LiRA-style attack |
| 6 | Statistics: mixed std conventions, non-reproducible t-tests, n = 5 | one script, sample std, paired tests, CIs, effect sizes, 10 seeds |
| 7 | Distribution shift: single seed | multi-seed, or drop the claim |
| 8 | No federated SSL baseline with the same unlabeled pool; MOON+DP untuned | add both |

Note: the frozen-encoder / phase-separated design belongs to the separate EPJ extension
paper (A-SplitFed-DP). Do not use it here; the two papers must stay distinct.

## Layout

```
data_prep/   cleaning + split diagnostics
src/         model / CSSL / DP utilities (copied from the original project)
legacy/      original run scripts, kept for reference while porting
data_clean/  generated datasets (git-ignored)
outputs/     experiment results (git-ignored)
reports/     data-cleaning and diagnostic reports (committed)
```

## Status

- [x] Step 1: cleaned datasets + diagnostics (`reports/`)
- [x] Step 2: main grid, label fraction 0.2, 10 seeds (`reports/summary_lf0.2.md`). Result: Fed-CSSL-DP does not beat FedAvg+DP on clean data
- [x] Pre-declared follow-up (label fractions 0.05/0.1, warm-up 5/10): no variant meets the rule (`reports/followup_decision.md`)
- [x] Confirmatory test (warm-up 5, 5% labels, 30 fresh seeds): NOT CONFIRMED (`reports/confirmatory_decision.md`)
- [x] Public-pretraining pilot (ε = 3, 8): contrastive FAIL; supervised public pretraining large gain, descriptive only (`reports/public_pilot_decision.md`)
- [x] Audit 2026-10-27 (branch audit-2026-10-27): privacy fix + corrected re-runs, exploratory E1–E4, 62 tests, revised manuscript (`reports/final_review.md`)
- [ ] Step 3: end-to-end DP variant (on hold)
- [ ] Step 4: stronger MIA
- [ ] Step 5: unified statistics, 10 seeds
- [ ] Step 6: decide on framing and journal

Python environment: torch 2.10, opacus 1.5.4 (`requirements-lock.txt`). Set `PY` to the interpreter for the shell scripts, `FEDCSSL_RAW_ROOT` to the raw-dataset directory and `FEDCSSL_LEGACY_ROOT` to the original study's processed data.

See [REPRODUCE.md](REPRODUCE.md) for full reproduction instructions.
