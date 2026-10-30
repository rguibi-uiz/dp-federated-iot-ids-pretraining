# Machine-disjoint evaluation: final report (2026-10-29)

Branch `experiment-machine-disjoint`. Pre-declaration commit `96a14dc` (plan, frozen splits, runner, analysis, tests); results and manuscript changes are in the following commit. Frozen tag `submission-candidate-2026-10-29` → `7bd40d5` is unchanged. It was `3fc11c1` before the commit-message rewrite earlier today; file trees are identical, see the private archive's `reports/commit_hash_map.md`. Nothing was pushed.

## A. Executive verdict
A meaningful **source-IPv4-disjoint** evaluation was possible for **TON-IoT** (3 outer splits) and **Bot-IoT** (4 outer splits, with a label-leaking column removed), and **not** for Edge-IIoTset. Under the pre-declared rule, at ε = 3 and ε = 8 on both datasets, **neither Δ_init nor Δ_private was consistent across held-out hosts**. Outcome: none of A–D; the result is "no consistent difference". The only consistent difference: on TON-IoT, non-private FedAvg beat DP from scratch in every split.

**Separate critical finding:** Bot-IoT's `subcategory ` column is a copy of the label and is an input feature in every Bot-IoT result of the submission candidate (`CRITICAL_botiot_label_leak.md`).

## B. Dataset feasibility (`feasibility_audit.md`)
- **Edge-IIoTset: NOT FEASIBLE.** Only two attributable hosts with more than 7 benign rows; non-IP records cannot be attributed to a machine; attack singletons are spoofed sources.
- **TON-IoT: FEASIBLE WITH RESTRICTIONS.** Many benign hosts; 3 major attacker addresses (94% of attacks), each with a different attack mix.
- **Bot-IoT: FEASIBLE WITH RESTRICTIONS.** 4 attacker addresses with similar attack mixes. The leaking column was removed, so these results are not comparable with the paper's Bot-IoT numbers.

## C. Grouping validity
The only identifier is the source IP. No device, session or populated MAC column exists. An address may be a VM, a container (`172.17.0.0/16`), a gateway or an external server. Records with IPv6, unspecified or non-IP sources are excluded, all benign: TON-IoT 2,185 rows, Bot-IoT 177. The claim is therefore **unseen source IPv4 hosts**, never unseen devices. A model can partly learn attacker-vs-benign host roles; this is unavoidable with one attacker per test set.

## D. Split verification
All three intersections (public∩private, public∩test, private∩test) are empty in all 7 splits. Partitions cover all attributable rows. Every partition has ≥100 rows of each class. Tests: `tests/machine_disjoint/test_group_disjointness.py`, covering determinism, hashes, disjointness, coverage, identifiers, and preprocessing isolation. Splits, counts and shares are in `split_design.md`. Cross-partition duplicates in model-input space are kept and counted: TON-IoT 4.5–7.0% of test rows, Bot-IoT 0%.

## E. Configuration
- **Model and training:** unchanged FedCSSLModel and FedAvg; 10 clients, Dirichlet α = 0.5; 30 rounds, 6 per round; batch 64; Adam lr 1e-3; round 30 released.
- **Methods:** public_only, scratch_eps{3,8}, pub_sup_eps{3,8}, fedavg.
- **Runs:** seeds 500–504, giving 210 runs; all completed on the first attempt (0 failures).
- **Preprocessing:** fitted on the public partition.
- **DP:** δ = 1e-5, `exact_steps=True`.

## F. Results (`results_tables.md`, `results/machine_disjoint/summary.json`, `runs.csv`, `per_group.csv`)

TON-IoT, ε = 3, AUC per split (mean over 5 seeds):

| Split (held-out attacker) | Public only | Scratch | Public + DP | Non-private | Δ_init | Δ_private |
|---|---|---|---|---|---|---|
| 1 (.30) | 0.889 | 0.813 | 0.894 | 0.926 | +0.082 | +0.006 |
| 2 (.31) | 0.491 | 0.923 | 0.919 | 0.946 | −0.005 | +0.428 |
| 3 (.32) | 0.849 | 0.644 | 0.640 | 0.681 | −0.004 | −0.209 |
| Mean | 0.743 | 0.793 | 0.818 | 0.851 | +0.024 | +0.075 |

- **TON-IoT at ε = 8:** Δ_init split means +0.062 / −0.007 / +0.051; Δ_private +0.005 / +0.427 / −0.158. Both NOT ESTABLISHED.
- **Bot-IoT (leak removed):**
  - Δ_init at ε = 3: +0.017 / −0.003 / +0.017 / +0.078. NOT ESTABLISHED (negative in one split).
  - Δ_private: +0.000 to +0.001 at both ε. NOT ESTABLISHED (below the 0.01 threshold; not a claim of equivalence).
  - Public only ≈ Public + DP ≈ 0.99 AUC.
- **Per-host findings:**
  - TON-IoT split 2: the public model flags 80% of the records of two `172.17.0.x` hosts, which are absent from the public pool.
  - TON-IoT split 3: all federated models flag 94–95% of benign host `.180`. The test attacker's xss traffic exists in the public pool (`.36`) but not at the private attackers, and the public model is best there.
- **Operational:** on TON-IoT, mean TPR at 1% FPR is ≤ 0.04 for every DP and public-only model.

Figure: `results/machine_disjoint/fig_machine_disjoint.pdf`. It is not added to the paper; the table suffices.

## G. Statistical analysis
- The unit of inference is the outer split (K = 3 or 4). Seeds are averaged within each split, never pooled as independent samples of unseen hosts.
- Decisions follow the pre-declared sign-consistency rule with a 0.01 threshold. No significance tests, so no multiplicity correction and no p-values.
- Descriptive t-intervals over splits are very wide (e.g. TON-IoT Δ_private at ε = 3: [−0.731, +0.880]). Three splits cannot support inference beyond the tested hosts.
- "NOT ESTABLISHED" is never read as equivalence.

## H. Privacy verification (`privacy_verification.md`)
- **Coverage:** every Proposition 1 assumption is checked.
- **Budgets:** σ recalibrated per (split, seed, ε): TON-IoT 0.97–3.47, Bot-IoT 1.27–3.78. The worst-client RDP ε is ≤ the target (3.000 / 8.000) in all 140 DP runs, and PRV is lower (≤ 2.76 / 7.34).
- **Step counts:** executed steps = rounds selected × ⌈m/64⌉ for all 1,400 client logs.
- **Excluded from the guarantee:** benchmark construction, the IPv4 restriction and the label-aware host assignment.

## I. Original versus new evaluation
- **Comparison:** the paper's Section 7.3 TON-IoT setting (public pool from other IPs, random test split) gave AUC 0.937–0.981 for the same four models. The new split means are 0.743–0.851, and TPR at 1% FPR collapses from 0.19–0.57 to ≤ 0.12.
- **Confounds:** test composition (one attacker, few benign hosts, 34–64% attacks), public pool (minor attack sources, 7.8% instead of ~20%), private attack sources (two instead of all), training size, attack-family coverage, the IPv4 restriction, and exact-step sampling. The drop is therefore **not attributed to host novelty alone**.
- **Cross-seed stability:** worse on unseen hosts. For example, public-only on split 3 has sd 0.156, against 0.06 before.

## J. Manuscript modifications (`paper/main.tex`, Sensors template unchanged)
- New subsection **7.5 "Generalization to Previously Unseen Source Hosts"**, with a new Table 10 generated by `make_tables.py: machine_disjoint()`. Later tables renumber automatically; no existing table content changed.
- **§7.3:** pointer to §7.5; label `sec:otherpub` added.
- **Contributions item 5:** one sentence.
- **§9.2 (RQ2):** one clause.
- **§9.5 Limitations:** the random-split sentence is rewritten (TON-IoT only, one attacker per split, addresses ≠ devices).
- **§10 Conclusions:** one sentence, and future work updated.
- **Abstract:** unchanged; the central conclusion ("not confirmed") is unchanged.
- **Bot-IoT** machine-disjoint results are **not** in the paper, because the paper's other Bot-IoT tables still contain the leaking feature (see M).
- **Build fix:** `paper/build.sh` now actually removes line numbers from `main_reading.pdf` (the class re-enabled them).
- The PDF grows from 19 to 20 pages.

## K. Reproducibility
- **Commands:** in `PREDECLARED_MACHINE_DISJOINT.md` §10 and in REPRODUCE.md.
- **Hashes (SHA-256, first 16 hex):**
  - split_manifest.json 0c2a83868ed3c414
  - PREDECLARED plan e4d96b74e1f9e7c5 (identical to the pre-declaration commit)
  - summary.json 08a86d25133aeb04
  - main.tex 1c3147afbe016055
  - main.pdf e9bdce41d02c43c6
  - main_reading.pdf 8c06f6625b5e2cac
- **Input hashes:** the data_clean input files are hashed inside the manifest and tested.
- **Per-run artifacts:** a JSON with metrics, confusion matrix, σ, per-client budgets and per-round history, plus an NPZ with float32 scores and argmax decisions.
- **Environment:** torch 2.10.0, opacus 1.5.4, scikit-learn 1.8.0, numpy 2.4.3; Intel Core Ultra 9 185H; 16 workers, 1 thread each.
- **Verification:**
  - Tests: full suite 273 passed.
  - Numerical audit: 25/25 VERIFIED.
  - Reproduction check: 4/4 reproduced exactly.
  - Build: 20 pages, 0 warnings.

## L. Strict reviews

**Reviewer 1 (IoT security): MAJOR REVISION.**
- *Strengths:* honest feasibility audit; Edge-IIoTset correctly declared infeasible; the IPv6/non-IP exclusion is conservative; per-host analysis shows *why* models fail (unseen container hosts, unseen attack families).
- *Major issues:*
  1. One attacker per test set: the test measures transfer to one attacker's attack suite, and TON-IoT attack suites differ by attacker.
  2. The Bot-IoT label leak (`subcategory `) invalidates the paper's Bot-IoT numbers as reported and must be fixed before submission.
- *Minor:* host roles are not verified against the dataset documentation.
- *Remaining limitation:* source IPs, not devices.

**Reviewer 2 (ML and statistics): MINOR REVISION for the new section.**
- *Strengths:* split-level inference, pre-declared rule committed before the runs (git), no split regeneration, paired seeds, no equivalence claims.
- *Major issue:* none for the new section; K = 3 is acknowledged.
- *Minor issues:* the 0.01 threshold is arbitrary but pre-declared; label-aware host assignment should be (and is) stated; the 4.5–7% cross-partition duplicates could be analysed as a sensitivity check.
- *Remaining limitation:* conclusions are conditional on three held-out attackers.

**Reviewer 3 (differential privacy): ACCEPT for the new section.**
- *Strengths:* exact-step mode removes the floating-point step discrepancy; σ recalibrated per partition; all 1,400 client budgets checked by tests; boundaries stated.
- *Minor:* say explicitly in the paper that exact-step mode differs from the historical runs. It does: "exactly ⌈m_k/64⌉ steps per epoch".
- *Remaining limitation:* the guarantee excludes benchmark construction and host assignment.

## M. Publication recommendation: **MAJOR SCIENTIFIC REVISION REQUIRED**
The new evaluation itself is valid and interpretable, and it strengthens the paper. It adds a negative-to-mixed result on unseen hosts that supports the paper's qualified conclusion and quantifies how fragile the AUC figures are. The blocker is the **Bot-IoT label leak**: every Bot-IoT number in the main grid, the public-pretraining tables and the operational table was computed with the label as a feature. Before submission, the authors must choose one of:
- (a) re-run the Bot-IoT configurations with `subcategory ` removed, under a versioned amendment of the corresponding plans (a correction, not a new analysis), and regenerate the tables; or
- (b) remove Bot-IoT from the paper and say why.

The centralized diagnostic (`botiot_leak_diagnostic.json`) suggests Bot-IoT stays near-separable without the column (gradient-boosting AUC 0.99998), so the qualitative "Bot-IoT is easy" statements may survive, but this must be re-measured for the DP models. Once that is done, the recommendation would move to READY AFTER ADMINISTRATIVE CORRECTIONS.
