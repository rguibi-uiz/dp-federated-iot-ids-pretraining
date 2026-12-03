# Pre-declared plan for the JCP round-1 revision (written and committed before any run)

Date: 2026-12-03. Manuscript: jcp-4738663. Review reports: `/home/rguibi/researchs/jcp_revision/review_reports_round1.md`
(comment ids R1.1–R1.7, R2.1–R2.8). Base commit: c37b229 (submitted version). Earlier plans, results and the
submitted manuscript are not modified; every new result below is written to new folders.

Conventions for all parts unless stated: δ = 1e-5; worst-case client ε from the RDP accountant (PRV reported);
"calibrated σ" = the existing bisection (`calibrate_sigma`) on the data-independent selection schedule so that
the worst-case client reaches the target ε; 30 rounds, 6 of 10 clients, 1 local epoch, batch 64, Adam 1e-3,
C_clip = 1, final-round release; `exact_steps = False` (as in the paper) except where stated; paired tests are
over seeds; Holm within each named family; a "significant" effect means Holm p < 0.05.
Per-record test scores are saved for every new run.

---

## Part A — self-supervised pretraining at a strong privacy level (R1.2) and SCARF (R2.5)

**Question.** Does the RQ1 answer change when σ is calibrated to ε = 8 (primary) or ε = 3 (secondary)
instead of σ = 1 (ε ≈ 20–36)?

**New objective (R2.5): SCARF** (Bahri et al., ICLR 2022), `fed_scarf_dp`. Same model, projection head and
schedule as the contrastive method; the two views are the original record and a corrupted copy in which a
random 60% of the features are replaced by the value of the same feature in a random record of the client's
own unlabeled pool (empirical marginal); InfoNCE with temperature 1.0 (SCARF defaults: corruption 0.6, τ = 1).
Pretraining uses the client's unlabeled pool only, exactly like the other objectives (setup A).

**A1 — main comparison (repeat of Table 6 under calibrated noise).**
- Datasets: edgeiiot, toniot, botiot; label fraction 0.2; seeds 0–9 (the seeds of Table 6, so each run is
  paired with its σ = 1 counterpart).
- Methods: FedAvg+DP (reference); contrastive every round; contrastive warm-up 5; masked reconstruction every
  round; masked reconstruction warm-up 5; SCARF every round; SCARF warm-up 5.
- ε ∈ {8, 3} (σ calibrated per run). Also SCARF and SCARF warm-up 5 at σ = 1 (seeds 0–9), to add SCARF to
  Table 6 itself.
- **Primary family (ε = 8):** ΔAUC (variant − FedAvg+DP), 6 variants × 3 datasets = 18 paired t-tests, Holm over 18.
  **Secondary family (ε = 3):** the same 18 tests, separate Holm.
- **Decision.** "Self-supervised pretraining helps at ε = 8" is supported only if at least one variant has a
  significant positive ΔAUC on at least 2 of 3 datasets in the primary family. Otherwise the RQ1 answer
  ("no significant AUC gain") is reported as holding at ε = 8 (and, from the secondary family, at ε = 3).

**A2 — warm-up confirmation (repeat of Table 7 under calibrated noise).**
- Label fraction 0.05; seeds 100–129; contrastive warm-up 5 vs FedAvg+DP; ε ∈ {8, 3}.
- Decision rule identical to `PREDECLARED_confirmatory.md` (primary ΔF1 at the default decision rule, Holm
  over 3 datasets; AUC safety test, Holm over 3), applied separately at ε = 8 (primary) and ε = 3 (secondary).
  The calibrated-threshold version of the test is Part B2.

---

## Part B — decision threshold calibrated outside the evaluation data (R1.3, R2.8, R2.6)

**Calibration / evaluation split.** For each dataset, the existing test set is split once, stratified by class,
into a calibration half V and an evaluation half T (`numpy.random.default_rng(2026)`; indices saved to
`results/revision_r1/threshold_split/<dataset>.npz` before any threshold is computed). For the unseen-host
evaluation, each outer split's test set is split the same way (seed 2026 + outer split index). V is never used
for training; T is never used for any choice. All thresholded metrics in Part B are on T; the fixed-0.5
results are also recomputed on T for a like-for-like comparison.

**Two pre-declared rules, each computed per run from that run's scores on V:**
- **Rule F (F1):** the threshold that maximizes F1 on V (candidates: all distinct scores on V).
- **Rule P (alert budget):** the lowest threshold with FPR ≤ 1% on V's benign records (i.e. the highest recall
  at a 1% false-alarm budget).

**B1 — Table 13 (operational metrics) with calibrated thresholds.** Corrected public-data runs at ε = 3
(`outputs_public_confirm_v2`, seeds 200–209, existing per-record scores) and the unseen-host runs. Report on T:
precision, recall, F1, FPR at 0.5 / Rule F / Rule P, and precision at a simulated 1% attack prevalence
(same importance-weighting as the paper). Descriptive (no tests). **Alarm load (R2.6):** expected false alarms
per day = FPR × benign flows per day, reported for illustrative volumes of 10^4, 10^5 and 10^6 benign flows per
day per monitored network, and the share of alarms that are true at 1% and 0.1% prevalence.

**B2 — Table 7 with calibrated thresholds.** The σ = 1 runs of Table 7 (seeds 100–129) are re-executed with
per-record scores saved (the code path is unchanged; every re-executed run must reproduce the stored F1 and
AUC exactly, otherwise the re-execution is reported as a deviation). Test: ΔF1 (warm-up − FedAvg+DP) on T at
Rule F, paired t-test, Holm over 3 datasets; same for the ε = 8 runs of A2.
**Pre-stated interpretation:** the paper attributes the confirmed fixed-threshold F1 gain to the operating point.
That attribution is supported if, on the datasets where the fixed-threshold gain was confirmed, ΔF1 at Rule F is
not significant and its 95% CI includes 0; it is contradicted if ΔF1 at Rule F remains significantly positive.

---

## Part C — DP-SGD hyperparameters tuned on public data only (R1.1)

**Grid** (9 configurations): learning rate ∈ {3e-4, 1e-3, 3e-3} × clipping norm C ∈ {0.25, 1, 4}
(the paper's setting, 1e-3 / 1, is in the grid).

**Tuning uses public data only.** For each of the 7 public settings of Table 9 (random 5% and 20% pools on the
three datasets, TON-IoT source-IP pool), each ε ∈ {3, 8} and each arm, using tuning seeds 950, 951, 952 (never
used elsewhere): draw the public pool with the tuning seed, split it 80/20 (stratified) into P_fit and P_val.
- Scratch arm proxy: federated DP-SGD on P_fit partitioned over 10 clients (Dirichlet α = 0.5, minimum 20
  records per client), σ calibrated to ε on these proxy clients, evaluated by AUC on P_val.
- Public + DP arm proxy: supervised pretraining (20 epochs) on one random half of P_fit, then federated DP-SGD
  on the other half partitioned the same way; AUC on P_val.
- Selection: the configuration with the highest mean P_val AUC over the 3 tuning seeds (ties → the paper's
  setting). No private record and no test record is used.

**Confirmatory re-test.** With the selected configuration per (setting, ε, arm), rerun scratch and Public + DP on
the real private clients, seeds 200–209, corrected (public-only) preprocessing. Family identical to
`PREDECLARED_public_confirmatory.md`: Δ_init (Public + DP − Scratch, tuned vs tuned), 7 settings × 2 ε = 14 paired
t-tests, Holm over 14, same "main claim" rule (random 5%, ε = 3, ≥ 2 of 3 datasets). Δ_private (tuned Public + DP
− Public only) reported with the same tests, separate Holm over 14.

---

## Part D — genuinely external public data: NetFlow-v2 cross-dataset (R1.4)

**Data.** NF-ToN-IoT-v2 and NF-BoT-IoT-v2 (Sarhan et al., 2022; UQ), which share the same 43 NetFlow-v2 features
but come from different testbeds and captures. Identifier columns are dropped (IPV4_SRC_ADDR, IPV4_DST_ADDR,
L4_SRC_PORT, L4_DST_PORT), as are the labels (Label, Attack). Cleaning as in the paper: exact duplicates and
feature vectors with both labels removed before splitting; each dataset class-balanced by subsampling
(fixed seed 2026). Private dataset: 50,000 records split 80/20 into training and test. Public pool: 5% and 20%
of the private training size, drawn from the other dataset. If a dataset has fewer distinct records of a class
than required after cleaning, sizes are reduced proportionally and reported.

**Directions.** D1: private NF-ToN-IoT-v2, public NF-BoT-IoT-v2. D2: private NF-BoT-IoT-v2, public NF-ToN-IoT-v2.
In-distribution reference (descriptive): public pool drawn from the private dataset's own training rows.

**Runs.** Preprocessing fitted on the public pool only. Methods: public only, Scratch, Public + DP (ε ∈ {3, 8}),
non-private FedAvg; Dirichlet α = 0.5 over 10 clients; seeds 700–709.

**Tests.** For each direction and pool size: Δ_init and Δ_private at ε = 3 and ε = 8, paired t-tests; one Holm
family over all of them (2 directions × 2 pool sizes × 2 Δ × 2 ε = 16). Reported as found; no claim is
restricted or extended beyond what this family shows.

---

## Part E — statistics: Wilcoxon, test-record bootstrap, plan timestamps (R1.6)

- Wilcoxon signed-rank p-values for every confirmatory paired comparison (existing and new).
- **Hierarchical bootstrap** (B = 2000, `default_rng(2026)`): each replicate resamples seeds with replacement
  and, independently, test records with replacement stratified by class (one record resample per replicate,
  shared by both arms and all seeds, because all seeds share the test set); the statistic is the mean over the
  resampled seeds of the paired difference in AUC (and in F1 where F1 is the registered metric). 95% percentile
  intervals. Applied to all confirmatory comparisons with stored per-record scores (contrastive confirmation,
  public confirmation, source-IP test, unseen hosts, and Parts A–D).
- Table 5 gains each plan's commit hash and commit date (from the repository history and
  `reports/commit_hash_map.md`).

---

## Part F — robustness of the federated setting (R2.4, R2.7) — exploratory

- **F1 (R2.4).** Edge-IIoTset and TON-IoT, random 5% public pool, ε = 3, seeds 200–209, Scratch and Public + DP
  (Public only is unchanged): (i) K = 20 and K = 50 clients (Dirichlet α = 0.5; min 200 / 100 records per client);
  (ii) participation 3 of 10 and 10 of 10 clients per round; (iii) feature-distribution skew: k-means with 8
  clusters fitted on the public pool (no privacy cost), then each cluster's records split over the 10 clients with
  Dirichlet α ∈ {0.1, 0.5}. Descriptive, like the existing α-sensitivity table.
- **F2 (R2.7).** Unseen-host evaluation: seeds 505–509 added to every outer split and method (10 seeds per split);
  same analysis, reported for 5 and 10 seeds. The number of outer splits cannot grow: it is bounded by the
  attacking source addresses in the benchmarks (TON-IoT: 94% of attack records from three addresses).

---

## Part G — what the record-level guarantee means for a host (R1.5) — descriptive / exploratory

- From the source-host identifiers kept for audit (g_train), report per dataset and per client the number of
  training flows per source host (median, 90th percentile, maximum), and the group-privacy guarantee this implies
  for a host contributing k flows (kε, k·e^{(k−1)ε}·δ).
- **Exploratory client-level run:** DP-FedAvg with client-level accounting (Poisson client sampling q = 0.6, each
  client's model update clipped to norm S = 1, Gaussian noise on the sum, σ calibrated so the client-level
  ε = 8 over 30 rounds), Edge-IIoTset random 5% pool, Public + DP and Scratch, seeds 200–209. Descriptive.

---

## Text-only revisions (no new runs)
R1.7 (abstract restricted to findings; correction history moved to one appendix; no contractions), R2.1
(quantitative abstract), R2.2 (introduction restructured: motivation with sourced statistics → gaps → RQs →
contributions), R2.3 (related-work comparison with DP-FL intrusion-detection studies), R1.3 citation of
Tantaroudas et al. (2026), R2.6 alarm-load discussion (numbers from B1). Every added reference is checked to exist.

## Reporting
Every part is reported whatever its outcome. Deviations from this plan (e.g. a dataset too small for a stated
size) are listed in the response letter and in `reports/revision_r1_decision.md`.
