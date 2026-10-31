# Paper A / Paper B overlap audit (2026-10-30)

**Paper A**: "Fed-CSSL-DP: Federated Contrastive Self-Supervised Learning with Differentially Private Fine-Tuning for IoT
Intrusion Detection under Non-IID Data". Source: `/home/rguibi/researchs/FED-CSSL-DP-FUTURE-INTERNET/manuscript/`
(`main.tex` + `sections/*.tex` + `tables/*.tex`). Earlier versions are in `original_snapshot/manuscript/`
(`access.tex`, `cose_cas.tex`). I only read Paper A. Nothing under `FED-CSSL-DP-FUTURE-INTERNET/` or `fed_cssl_dp/`
was modified.

**Paper B**: "What Actually Helps Differentially Private Federated Intrusion Detection for the Internet of Things? A
Leakage-Controlled Evaluation of Self-Supervised and Public-Data Pretraining". Source:
`/home/rguibi/researchs/improved_fed_cssl_dp-botiot-fix/paper/main.tex` (HEAD `0c02cee`, correction v2 for the
self-supervised preprocessing is in progress; Paper B's self-supervised numbers below are pre-v2 and are used only to
characterize the design).

Abbreviations below: A = Paper A, B = Paper B. `A:05_setup.tex:L39` = `manuscript/sections/05_setup.tex`, line 39.
`B:L230` = `paper/main.tex`, line 230.

---

## 0. Bottom line

* **Same authors, same method, same three public benchmarks, same model and federated settings.** B's
  "Contrastive + DP, every round" arm is A's Fed-CSSL-DP algorithm, and B's "Fed-CSSL" row uses A's method name
  (`B:tables/tab_main_grid.tex`, `B:L230`). B's leakage audit (55.9 % TON-IoT test-in-train, the Bot-IoT
  `subcategory ` leak) partly audits the preprocessing that A's earlier versions used (§2.4).
* **No reused text, figures, tables, result files or proofs.** 8-gram text overlap is 0–0.57 % of A's words and
  consists only of dataset lists, affiliations and one standard accounting phrase (§2.1). No figure file is shared
  (§2.2). Each paper's numbers come from its own runs (§2.3).
* **The conclusions conflict** wherever A keeps its original claims. A's current results/conclusion files
  (`06_results_original.tex`, `07_conclusion.tex`) still say Fed-CSSL-DP is "competitive" and gives "clearest gain"
  under label scarcity. B finds no AUC gain in any pre-declared test, and significant losses when pretraining runs every round.
  A's own *revised* tables (`tables/tab_main.tex`, `tab_paired.tex`, `tab_scarcity.tex`) already agree with B's
  direction, with one exception (TON-IoT, 10 % labels, §3).
* **Paper A is not submitted to Future Internet.** Its own README says "NOT READY FOR SUBMISSION", and the source does
  not compile (§4).
* **Verdict.** B on its own carries **no substantive duplicate-publication risk**. The risk is concentrated on A: a
  corrected A would duplicate B's self-supervised half, and an uncorrected A would contradict it. B needs a disclosure to the
  editor and, preferably, one sentence that says where the "original preprocessing" and the evaluated
  method come from. B does not need to change its design (§5–6).

---

## 1. Comparison matrix

| Item | Paper A (Future Internet revision workspace) | Paper B | Evidence |
|---|---|---|---|
| Research question | "Can a federated contrastive SSL pipeline support DP fine-tuning ... without utility collapse ..., and how does its utility behave as DP noise is varied?" | RQ1: does SSL on unlabeled client traffic help federated DP IDS? RQ2: does public supervised pretraining beat scratch *and* public-only? RQ3: how do dedup, source-machine separation, privacy boundary and operational metrics change conclusions? | A:01_introduction.tex:L32; B:L53–55 |
| Claimed contributions | (1) Fed-CSSL-DP architecture; (2) controlled comparison vs FedAvg+DP, MOON+DP, FedProx+DP; (3) σ sweep; (4) label-scarcity analysis; (5) synthetic Dirichlet-shift study; (6) MIA on the unprivatized encoder; (7) runtime overhead + privacy-regime statement | (1) leakage audit (TON-IoT 55.9 % duplication, Bot-IoT `subcategory ` leak, private statistics in preprocessing); (2) privacy boundary as a Proposition with exclusions, two accountants; (3) pre-declared tests; (4) largely negative SSL result (contrastive + masked reconstruction, warm-up, linear probe); (5) qualified public-pretraining result, unseen-host evaluation, 1 % prevalence metrics | A:01_introduction.tex:L43–55; B:L60–64 |
| Architecture | MLP encoder (two hidden layers + latent), 2-layer projection head, linear classifier; NT-Xent (τ = 0.2); Stage 1 CSSL on D_u (no DP) then Stage 2 DP-SGD on D_l, **every round**; FedAvg of encoder + head + classifier | Same MLP (d→128→128→64), linear classifier, 64→64→32 projection (plus a 64→d decoder for masked reconstruction); NT-Xent τ = 0.2, Gaussian noise 0.05 + 10 % masking; SSL every round **or warm-up R_w = 5/10**; plus public-pretraining setup B | A:05_setup.tex:L80–82, A:04_method.tex:L295–336; B:L165, L183 |
| Datasets | Bot-IoT, TON-IoT (network subset), Edge-IIoTset (ML CSV); binary | Same three; binary | A:05_setup.tex:L7–19; B:L109 |
| Dataset versions / files | TON-IoT and Edge-IIoTset re-cleaned from A's **own earlier balanced CSVs** (`original_snapshot/data_processed/processed_toniot/toniots_balanced.csv`, `processed_edgeiiot/edgeiiot_balanced.csv`). Bot-IoT: all benign records + attacks from the **first release file only (Reconnaissance/Service_Scan)** | TON-IoT `train_test_network.csv` as distributed now (211,043 rows, SHA-256 recorded); Edge-IIoTset ML file (157,800 rows); Bot-IoT all 74 files (231,543 rows loaded: all benign + a per-file sample of attacks) | A:scripts/prepare_corrected.py:L34–36, L92–136; A:05_setup.tex:L11; B:L109, B:tables/tab_leakage.tex |
| Sizes after cleaning | Bot-IoT 19,083 / 19 features; TON-IoT 47,223 / 38; Edge 47,497 / 32 | Bot-IoT 19,080 / 19; TON-IoT 47,828 / 35; Edge 47,900 / 29 | A:05_setup.tex:L30–32; B:tables/tab_leakage.tex |
| Preprocessing & dedup | Remove identifiers and target-derived columns (name-normalized, automated test); dedup **before** split, drop label-conflicting groups (2,151 TON rows); scaler fitted on the training split; drop test rows equal to a training row after scaling (436 TON, 4 Edge) | Remove identifiers / leaky Edge columns; dedup before split, drop ambiguous (12 TON); undersample to balance; SSL setup: column filter + imputation + scaler fitted on training split (**v2 refits on the union of unlabeled pools**); public setup: fitted on the public pool only | A:05_setup.tex:L39–41; B:L112, L115; B:reports/CORRECTION_ssl_preprocessing_v2.md |
| Train/test split | 80/20 stratified random | 80/20 stratified random; also source-IP public pools and a source-IPv4-disjoint public/private/test evaluation (TON-IoT, Bot-IoT) | A:05_setup.tex:L39; B:L113, L154–156 |
| Label fractions | Disjoint, nested, fixed pools; main f = 0.5; scarcity f ∈ {0.05, 0.1, 0.2, 0.5}; FedAvg/FedAvg+DP also at f = 1 | Disjoint fixed pools; main 20 %; follow-up 5 %, 10 %; confirmatory 5 %; public setup: private clients fully labeled | A:05_setup.tex:L53; B:L183, L243 |
| Clients / α | K = 10, Dirichlet α = 0.5 (shift study 0.5 → 0.1) | K = 10, α = 0.5 (exploratory α ∈ {0.1, 0.5, 1.0}) | A:05_setup.tex:L49–51, L125–126; B:L165, L338 |
| Rounds / participation | 30 rounds, participation 0.6, 1 local epoch each stage, batch 64, Adam 1e-3 | 30 rounds, 6 of 10 clients, 1 local epoch, batch 64, Adam 1e-3 | A:05_setup.tex:L82; B:L165 |
| Privacy mechanism | Opacus DP-SGD, C = 1, σ = 1 (sweep 0.5/1/1.5), δ = 1e-5; per-client persistent RDP at the Poisson rate actually used; aggregation weights = labeled-pool sizes; PRV used only in a verification table | Opacus DP-SGD, C = 1, σ = 1 (SSL grid) or σ calibrated to ε ∈ {3, 8} (public setup); q_k and aggregation weights from **public declared sizes m_k**; empty batches noised; RDP + PRV for every budget | A:03_system_model.tex:L164; A:05_setup.tex:L86; A:tables/tab_accounting.tex; B:L92, L168 |
| ε (worst client) | f = 0.5, σ = 1: 20.84 / 12.67 / 19.66 (Bot / TON / Edge) in `tab_main.tex`, but 19.93 / 11.96 / 18.15 in `tab_accounting.tex` (internal inconsistency, files are mid-update); original version: ≈24 / 6.7 / 10 | 20 % labels, σ = 1: ≈21.8 / 25.0 / 25.9 (Edge / TON / Bot); 5 % labels ≈26–32; public setup ε = 3 and 8 | A:tables/tab_main.tex, tab_accounting.tex, 07_conclusion.tex:L9; B:tables/values.tex, L259 |
| Privacy guarantee statement | Prose, record-level, for **labeled** records only; justified by D_u ∩ D_l = ∅; explicitly no end-to-end DP; data preparation treated as public; no proposition or proof | Proposition 1 with a proof sketch (Poisson-subsampled Gaussian, adaptive composition, public m_k, post-processing). Exclusions: (i) benchmark construction; (ii) SSL setting conditional on U_k; (iii) pre-correction public runs; (iv) ideal randomness | A:03_system_model.tex:L157–164; B:L98–104 |
| Empirical privacy | MIA (SSL-loss and CE-loss scores, global and per-client models), 5 seeds | None (stated limitation) | A:tables/tab_mia.tex; B:L423 |
| Statistical methodology | 5 seeds; mean ± sample SD; paired t-test + Wilcoxon, 95 % CI, Holm within each table; no pre-declaration | 10 seeds (30 fresh seeds for the confirmatory test); paired t, 95 % CI; Holm within **pre-declared, version-controlled** families with fixed decision rules; exploratory results marked | A:05_setup.tex:L117; B:L189, L199–203 |
| Headline numbers | *Original (still in results/conclusion files)*: TON F1 0.9847 vs 0.9847, Edge 0.7456 vs 0.7446 (p = 0.98), TON 20 % labels F1 0.9716 vs 0.9202, MIA ≈ 0.51. *Revised tables*: Fed-CSSL-DP minus FedAvg+DP at f = 0.5, ΔAUC +0.0003 / −0.0066 / −0.0044 (Bot / TON / Edge), all Holm p = 1.0; scarcity ΔAUC mostly negative, but TON 10 % **+0.0419 (Holm p = 0.018)** | Every-round contrastive vs FedAvg+DP at 20 %: ΔAUC −0.019 Edge (p = 0.007), −0.015 TON (p < 0.001), −0.012 Bot (p = 0.018), unadjusted; warm-up within 0.008; follow-up family (48 tests) not passed; 5 % warm-up confirmatory test: F1 gain TON/Bot, no AUC gain; public supervised pretraining beats scratch in 14/14 tests but does not beat public-only *(SSL numbers pending v2 rerun)* | A:06_results_original.tex:L130–138, L546–548; A:07_conclusion.tex:L5–7; A:tables/tab_paired.tex, tab_scarcity.tex; B:L230, L243, L294–296 |
| Figures | Conceptual diagrams (`fig1.png`, `architecture_model.png`, `contrastive_learning_pipeline.png`, `dp_sgd_process.png`, `fig_exp_protocol.png`, all carried over from the IEEE version), plus `fig_rounds`, `fig_sigma`, `fig_label_scarcity`, `fig_per_client_eps` | `fig_design.tex` (TikZ), `fig_curves.pdf`, `fig_forest.pdf`, `fig_srcip.pdf` | A:manuscript/figures/; B:paper/figures/ |
| Tables | notation, datasets, settings, main, paired, accounting, scarcity, σ sweep, shift, ablation, MIA | leakage, split diagnostic, accounting (one run), protocol, main grid, confirmatory, probe, public random, source-IP, α, unseen hosts, operational, costs, appendix tables | A:manuscript/tables/; B:paper/tables/ |
| Conclusions | *As currently written*: "The Fed-CSSL-DP design shows that it can [coexist with DP-SGD]"; F1 "statistically comparable"; "clearest gain ... under label scarcity on TON-IoT" | SSL "did not improve AUC under DP in any pre-declared test"; the largest effects are methodological (leakage) | A:07_conclusion.tex:L3–7; B:L427 |

---

## 2. Duplicated evidence

### 2.1 Text
I measured overlap with a word n-gram script (LaTeX commands and citations stripped). The script is in the session scratchpad
and is not part of either repository.

| Paper A file | Words | Share of A's words in 8-grams shared with B |
|---|---|---|
| sections/01_introduction.tex | 1,782 | 0.45 % |
| sections/02_related_work.tex | 2,525 | 0.00 % |
| sections/03_system_model.tex | 1,790 | 0.00 % |
| sections/04_method.tex | 4,693 | 0.23 % |
| sections/05_setup.tex | 2,605 | 0.31 % |
| sections/06_results_original.tex | 9,747 | 0.33 % |
| sections/07_conclusion.tex | 534 | 0.00 % |
| original_snapshot/.../cose_cas.tex | 24,658 | 0.52 % |
| original_snapshot/.../access.tex | 24,774 | 0.57 % |

The longest shared runs are all generic: affiliation lines; "on Bot-IoT, TON-IoT and Edge-IIoTset" (A:01_introduction.tex:L45
↔ B:L73); and "[s_k/T_k] is the number of rounds in which client k is [selected]" (A:04_method.tex:L229 ↔ B:L99). With
6-grams the only additions are "updates can still leak information about local" (A:02_related_work.tex:L49 ↔ B:L47) and
"differentially private stochastic gradient descent (DP-SGD)". **No substantial passage is reused.** About 25 citation keys are
shared, all of them standard references (Abadi, Mironov, McMahan, the dataset papers, MOON, FedProx, ...). B's `refs.bib`
header still reads "Bibliography for Fed-CSSL-DP" (`B:paper/refs.bib:L2`). That comment is not visible in the PDF but shows
the bibliography was inherited from A.

### 2.2 Figures and tables
MD5 comparison: no file in `B:paper/figures/` matches any file in `A:manuscript/figures/` or A's `original_snapshot`. The
diagrams A shares are with its own IEEE version, not with B. No table is shared. B's table generators read B's outputs only.

### 2.3 Training runs and result files
* A's revised numbers come from A's own runs (`A:experiments/revised/run_revised.py` → `A:results/revised/*/seed_*/results.json`,
  seeds 42/123/456/789/1000). Those runs read A's own corrected data (`A:data/corrected/`, built by
  `A:scripts/prepare_corrected.py`).
* B's numbers come from B's runs (`B:outputs*`, seeds 0–9, 100–129, 200–209, 300–309, 500–504;
  `B:reports/experiment_provenance.md`).
* Seeds, data files and dataset sizes all differ. **No run or result file is reused** in either direction.
  A's working tree has uncommitted changes to its revised tables and results (`git status`), so A's numbers are not final.

### 2.4 Substantive (non-textual) links that an editor would consider related work
1. **Same method.** B's every-round contrastive arm is A's Fed-CSSL-DP algorithm (same encoder, NT-Xent τ = 0.2, the same
   augmentations, same order of the CSSL then DP-SGD stages, same aggregation of all heads). B's main-grid table names the
   non-private variant "Fed-CSSL", which is A's name (`B:tables/tab_main_grid.tex`, `B:L230`). B's README calls the repository
   an "Improved experimental version of Fed-CSSL-DP" (`B:README.md:L3`).
2. **B's leakage audit measures A's earlier pipeline.** B's "Test in train ... under the original preprocessing" column
   (55.9 % for TON-IoT, `B:tables/tab_leakage.tex`, `B:L60`) and the "Original split" row of the split diagnostic
   (`B:tables/tab_split_diag.tex`) are computed on A's processed arrays (`B:data_prep/prepare_clean.py:L28, L201–208`;
   `B:data_prep/split_diagnostic.py:L25`, env `FEDCSSL_LEGACY_ROOT` = "the original study's processed data",
   `B:README.md:L51`). B does not say whose "original preprocessing" this is.
3. **The same Bot-IoT `subcategory ` leak** is present in A's original results (A:reports/reproducibility/DEPENDENCY_MAP.md,
   defect D1) and in B's "first analysis" (B:L115). B reports the leak only as an error in its own first analysis, which is
   accurate for B.
4. **Shared privacy reasoning, not a shared proof.** Both papers state that unprivatized pretraining on fine-tuning records
   breaks the guarantee and that disjoint pools give a conditional, labeled-record guarantee (A:03_system_model.tex:L162–164;
   B:L104 (ii), L417). B's Proposition 1 and its proof sketch (B:L98–102) do not appear in A, which has no proposition. This is a
   standard DP-SGD argument written independently, not reused text.
5. **Shared design choices that are acceptable.** Public datasets, Opacus DP-SGD, RDP/PRV accountants, FedAvg/FedProx/MOON,
   Dirichlet partitioning, the MLP model and hyperparameters. Reusing these is normal for follow-up work by the same group,
   as long as the relationship is disclosed.

**Assessment.** None of A's text, figures, tables, run outputs or proofs is reused in B. The overlap is in **subject**: B
re-evaluates A's method on corrected data and reaches a different verdict. That is related-manuscript overlap that must be disclosed. It is not duplicate publication by B.

---

## 3. Contradictions and the design differences that may explain them

### 3.1 Where they conflict
| Claim in A | B's finding | Status |
|---|---|---|
| Fed-CSSL-DP is "competitive with three supervised federated DP baselines" and "statistically comparable" in F1 (A:06_results_original.tex:L546; A:07_conclusion.tex:L5) | Every-round contrastive pretraining **loses** AUC against FedAvg+DP on all three datasets (significant, unadjusted, on Edge and TON; B:L230). B's follow-up family: "significantly worse in four comparisons and better in none" (B:L243) | **Conflict** with A's original text. A's revised `tab_paired.tex` shows the same negative direction (TON ΔAUC −0.0066, Edge −0.0044) but not significant with n = 5 after Holm. This is not a contradiction of B, only lower power |
| "The clearest gain ... under label scarcity on TON-IoT ... 20 % labels F1 0.9716 vs 0.9202" (A:07_conclusion.tex:L7; A:06_results_original.tex:L548) | No AUC gain at 5 %, 10 % or 20 % labels in the pre-declared 48-test family. The 5 % warm-up F1 gain is an operating-point shift, not better ranking (B:L243, L259) | **Conflict** with A's original text. A's revised `tab_scarcity.tex` gives TON 20 % ΔAUC −0.0125 (Holm p = 1.0) and F1 0.9080 vs 0.9123, so A's own corrected data no longer supports its claim |
| A's revised `tab_scarcity.tex`: TON-IoT 10 % labels, ΔAUC **+0.0419, Holm p = 0.018** (F1 lower: 0.8707 vs 0.9096) | B: every-round contrastive at 10 % labels on TON-IoT shows no significant AUC gain in the Holm family of 48 (B:L243; `B:tables/tab_contrastive_tests.tex`) | **Open conflict** between the two corrected pipelines. One significant positive cell in A (n = 5) against none in B (n = 10, a larger family). Until A's tables are final and B's v2 rerun is done, neither paper should be cited as settling this cell |
| MIA AUC ≈ 0.51 shows "no detectable membership-leakage channel" (A:01_introduction.tex:L53) | On a split with heavy train–test duplication, membership is ill-defined and an AUC near 0.5 is uninformative (B:L131, L85) | **Conflict** with A's original TON-IoT MIA. A's revised MIA runs on deduplicated data, which addresses this |
| A's original framing (A:01_introduction.tex:L24, L36): CSSL "aims to preserve classification utility under DP-SGD by applying the private optimizer in a better-organized representation space" | Linear probe: SSL encoders beat a random encoder but trail a supervised one; a random encoder already reaches 0.87–0.99 AUC (B:L270, L411) | **Conflict in interpretation.** B's diagnostic gives a reason why A's hypothesis is unlikely to hold on these feature sets |
| Both papers: SSL without DP adds nothing over FedAvg (A revised `tab_main.tex`; B:L230) | Same | **Agreement** |
| Both papers: FedProx+DP (μ = 0.01) ≈ FedAvg+DP | Same | **Agreement** (A revised `tab_main.tex`; B:L230) |

### 3.2 Design differences that could explain the remaining disagreements
1. **Data source and size.** A re-cleans its own earlier balanced TON-IoT and Edge-IIoTset CSVs (38 and 32 features; 2,151
   label-conflicting TON rows removed). B rebuilds from the official files (35 and 29 features; 12 ambiguous TON rows).
   Different encoding and column sets give different tasks, as the gap in ambiguous rows shows.
2. **Bot-IoT task.** A: benign vs Service_Scan only, from one file. B: benign vs a per-file sample over 74 files. These are
   different attack mixes.
3. **Label fraction.** A's main comparison uses f = 0.5 (the labeled pool equals the unlabeled pool in size). B's uses 20 %
   (the unlabeled pool is four times larger). The two scarcity grids overlap only at 5/10/20 %.
4. **Schedule.** A only runs CSSL every round. B also runs warm-up 5/10, which is the only variant with any confirmed effect.
5. **Privacy parameters and ε.** At σ = 1, ε differs because the labeled pool sizes differ (e.g. TON-IoT ≈12.7 in A vs
   ≈25.0 in B). A computes q from the actual pool sizes and weights aggregation by labeled-pool size. B uses public declared
   sizes m_k and noises empty batches.
6. **Preprocessing fit population.** Both papers fitted the scaler on the full training split, which includes labeled records.
   B's correction v2 refits on the unlabeled pools. A treats data preparation as public (A:03_system_model.tex:L164). This
   affects the guarantee more than utility.
7. **Post-scaling dedup.** A removes test rows that equal a training row after scaling (436 TON). B re-deduplicates after
   column selection. Their test sets differ slightly.
8. **Seeds and power.** A uses 5 seeds and Holm within each table, with no pre-declaration. B uses 10 seeds (30 for the
   confirmatory test) in pre-declared families. With 5 seeds A cannot detect B-sized effects (≈0.015 AUC), and a single
   p = 0.018 among 24 tests is fragile.
9. **Primary metric and rule.** A reports F1 alongside AUC, and its original claims rest on F1 and variance. B's primary
   metric is AUC (F1 for the confirmatory rule only) and B separates operating-point gains from ranking gains.
   Part of the disagreement is therefore a metric choice, not a contradiction about the same quantity.
10. **Evaluation split.** Both use random 80/20 splits for the SSL comparison. B adds source-machine evaluations that A lacks.
    The disagreement does not come from the split.

**Plain statement.** On corrected data the two papers mostly point the same way: no utility benefit from per-round contrastive
pretraining under DP. A's revision workspace already shows this. The conflict is between B and **A's written claims**, which are still
the original (pre-correction) ones in A's results and conclusion files, plus one unexplained positive cell (TON-IoT,
10 %) in A's revised scarcity table.

---

## 4. Paper A's status as evidenced in its files

* **Submission history (from files, not verified against the journals):**
  * IEEE Access first submission: cover letter `original_snapshot/manuscript/cover_letter.txt` (dated 2026-04-23 on disk).
    The manuscript ID Access-2026-18956 appears in `original_snapshot/feedback/feddbacks/response_to_reviewers_DRAFT.md:L8`
    and `cover_letter_resubmission.txt:L4`.
  * Resubmission letter dated 2026-06-19 on disk (`cover_letter_resubmission.txt`).
  * The second round was rejected, recorded as Access-2026-29864 on 2026-08-03 (`B:README.md:L11`;
    `A:reports/reviewer_audit/REVIEWER_MATRIX.md:L4`). That file states the **decision letter itself is not on disk**.
  * A Computers & Security cover letter exists (`original_snapshot/manuscript/cover_letter_COSE.md`, 2026-09-07). **Whether
    it was submitted there, or to JISA, is unknown** (A:reports/overlap/RELATED_MANUSCRIPT_DISCLOSURE.md:L36 lists this as an open
    author question).
* **Future Internet:** a revision workspace only. `README.md:L6`: "**Current verdict: NOT READY FOR SUBMISSION**".
  `reports/submission/SUBMISSION_READINESS.md`: "NOT READY. Do not submit"; gates G2 (leakage), G3 (privacy), G6
  (baselines) and G8 (contradiction with known evidence) FAIL.
* **The manuscript is incomplete.** `main.tex:L45` inputs `sections/00_abstract` and `main.tex:L56` inputs
  `sections/06_results`, but neither file exists. Only `06_results_original.tex` exists, and it holds the pre-correction
  numbers. `07_conclusion.tex` still has the original claims and ε values (≈24 / 6.7 / 10). There are open `\confirm{}` placeholders (main.tex
  L61, L65, L71, L73). Revised tables and results have uncommitted changes, and the ε values differ between `tab_main.tex` and
  `tab_accounting.tex`.
* **Whether A's numbers come from its own runs:** yes. The revised tables come from `A:results/revised/` (A's runner, A's seeds, A's
  corrected data). No B output is used, and A's CLAUDE.md forbids copying B's text, tables, figures or numbers.
* **Not found:** any Future Internet manuscript ID, any acceptance, any preprint (no arXiv/TechRxiv record in A's files).
  **Status at MDPI: unknown / apparently not submitted.**

---

## 5. Disclosure text for Paper B

### 5.1 Paragraph for the cover letter / "related manuscripts" field (adapt the bracketed items; no IDs invented)

> **Related manuscript.** The same four authors previously wrote a manuscript titled "Fed-CSSL-DP: Federated Contrastive
> Self-Supervised Learning with Differentially Private Fine-Tuning for IoT Intrusion Detection under Non-IID Data". It
> proposed a federated contrastive pretraining method with DP-SGD fine-tuning and evaluated it on Bot-IoT, TON-IoT and
> Edge-IIoTset. That manuscript was not accepted at IEEE Access and is [not under review at any journal / under revision and not
> currently submitted / under review at ___ (author to confirm)]. The present submission is a separate study. It
> re-evaluates that method, as one of several pretraining strategies, under a leakage-controlled protocol: deduplication before
> splitting, removal of target-derived columns, disjoint labeled and unlabeled pools, pre-declared tests, and new public-data
> pretraining experiments. It uses the same public datasets, model architecture and DP-SGD tooling as the earlier
> manuscript, and part of its leakage audit (the train–test duplication rate under the original preprocessing) was measured on
> the earlier study's processed data. No text, figures, tables or experimental results are reused, and every number in
> the present submission comes from new runs. Its conclusions differ from those of the earlier manuscript: on the corrected
> data, self-supervised pretraining did not improve AUC under DP. We can provide the earlier manuscript to the editor on request.

If A is ever submitted again (to Future Internet or elsewhere), both submissions must disclose each other, and the
bracketed status must be updated at that time.

### 5.2 How Paper B should refer to Paper A
B should not cite an unpublished, rejected manuscript as a reference. One sentence in Section 4 is enough to make the
provenance transparent. For example, after "under the original preprocessing" (B:L118) or in the Methods (B:L183): *"The
contrastive configuration evaluated here (pretraining every round, followed by DP-SGD fine-tuning) and the original preprocessing
in Table 1 are those of an earlier, unpublished study by the same authors; all results reported here are from new runs."* If A
is ever published, replace this sentence with a citation.

---

## 6. Verdict

**Duplicate-publication risk for Paper B: LOW** (no substantive reuse), **conditional on disclosure**.
* There is no reuse of text (≤0.6 % generic n-gram overlap), figures, tables, run outputs or proofs. B's contributions (leakage audit
  across three datasets, Proposition 1 with two accountants, pre-declared families, masked reconstruction and linear probe,
  public-data pretraining with the public-only baseline, unseen-host evaluation, 1 % prevalence metrics) are not in A.
* The material overlap is that B's SSL arm *is* A's method on the same benchmarks. That is a re-evaluation and has to be
  disclosed, but it does not prevent publication.

**Risk on Paper A's side: HIGH.** A submittable A would either (i) report the corrected, essentially negative SSL result
already in B (same authors, method, data and publisher family), which duplicates B's RQ1, or (ii) keep the original claims
that B, and A's own revised tables, contradict. A's own audit reaches the same conclusion (`A:reports/overlap/OVERLAP_AUDIT.md`,
"Risk assessment: HIGH"; `SUBMISSION_READINESS.md`, option 1 "Submit Paper B only").

**What Paper B must change:**
1. **Must:** disclose the related manuscript to the editor (§5.1) and state its true current status. The authors must
   confirm whether A is under review anywhere (COSE/JISA status unknown).
2. **Should:** add the one-sentence provenance note (§5.2), so that "original preprocessing" and the "Fed-CSSL" label are
   not unexplained. Optionally, also replace the "Fed-CSSL" name in `tab_main_grid.tex` and B:L230 with a descriptive label
   ("Contrastive, no DP"). This avoids an undefined method name. It is not required.
3. **Housekeeping:** the `refs.bib` header comment "Bibliography for Fed-CSSL-DP" (invisible in the PDF) can be renamed.
4. **Must not:** import A's σ sweep, MIA, distribution-shift or runtime material into B. That would turn related work into
   duplicated contributions and is not needed for B's research questions.
5. **After the v2 rerun:** when B's corrected SSL numbers are final, re-check the TON-IoT 10 % cell against A's
   `tab_scarcity.tex` (+0.0419, Holm p = 0.018). If A is ever revived, that discrepancy must be explained (data source, f,
   n = 5). Nothing in B needs to change because of it.
