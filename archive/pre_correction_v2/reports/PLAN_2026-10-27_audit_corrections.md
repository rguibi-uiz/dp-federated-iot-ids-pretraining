# Plan: corrected re-execution and exploratory additions (written and committed before any run)

Date: 2026-10-27. Branch: audit-2026-10-27.

## Why

The privacy audit found that the public-pretraining experiments (`outputs_public*`) used
features whose column selection and median imputation were fitted on the full training split,
which includes the private clients' records. The manuscript's "end-to-end DP" claim for those
experiments therefore does not hold as implemented. With preprocessing fitted on the public pool
only, the retained feature set changes (for example Edge-IIoTset with a source-IP pool keeps 16
instead of 29 columns), so the results may change.

## Part R: corrected re-execution of the two pre-declared public tests

Not new confirmatory tests. These are the same pre-declared tests, with the same seeds, settings
and decision rules, re-executed on the corrected pipeline (`preprocess="public"` in
`fedcssl.public.build_public_private`, which keeps the public pool and client partition identical
to the original runs for each seed). Original and corrected results are both reported.

- **R1** = `reports/PREDECLARED_public_confirmatory.md` with seeds 200–209 →
  `outputs_public_confirm_v2/`. The public-only model (previously a separate descriptive script)
  is run inside the same grid.
- **R2** = `reports/PREDECLARED_public_srcip.md` with seeds 300–309 → `outputs_public_srcip_v2/`.
- Test scores are saved, so PR-AUC and TPR at FPR ≤ 1% can be reported. They are additional,
  descriptive metrics and do not enter the decision rules.

## Part E: exploratory additions (not confirmatory; no decision rule beyond description)

- **E1: second self-supervised objective.** Masked-feature reconstruction (a denoising
  autoencoder in the VIME family: 10% feature masking, MSE reconstruction of the clean input
  through a linear decoder on the 64-d representation). Chosen because it is a standard tabular
  objective with a per-sample loss (no in-batch negatives) and needs no new dependency.
  Setup A of the manuscript (20% labeled / 80% unlabeled pools, σ = 1), every-round and
  warm-up 5 schedules, seeds 0–9, all three datasets. Compared with the existing FedAvg+DP and
  contrastive runs (same seeds, same pools).
- **E2: linear-probe diagnostic (non-private).** Federated self-supervised pretraining only
  (30 rounds on the unlabeled pools, no labels), then a logistic regression on frozen 64-d
  features of the pooled labeled data, evaluated on the test set. Encoders: random init,
  contrastive, masked reconstruction, and a supervised FedAvg encoder as reference.
  Seeds 0–4, three datasets. Diagnostic of representation quality only, not a proposed method.
- **E3: heterogeneity sensitivity.** Edge-IIoTset, random 5% public pool, corrected
  preprocessing, ε = 3, Dirichlet α ∈ {0.1, 1.0} (α = 0.5 comes from R1), methods scratch,
  pub_sup and public_only, seeds 200–209. σ is re-calibrated per run because client sizes change.
- **E4: deployment-cost measurements** on this workstation (CPU and GPU), no IoT hardware.
- **E5: incremental private value**, computed from R1/R2: Δ_init = pub_sup DP − scratch DP and
  Δ_private = pub_sup DP − public_only, mean, sd, 95% CI, with Holm p-values only where the
  comparison belongs to a pre-declared family.
- **E6: prevalence analysis** from the saved R1/R2 scores: precision, F1 and PR-AUC when the
  test attack prevalence is subsampled to 1% and 10% (repeated subsampling), at the fixed
  threshold 0.5.

## Not done in this round (resource or data limits)

- Three-way machine-disjoint public / private / test splits: the test set remains the original
  random split (documented as a limitation).
- Naturally imbalanced test sets from the raw releases: the testbed captures are attack-heavy
  (TON-IoT 76% attacks; Bot-IoT > 99.9% attacks), so their natural prevalence does not represent
  deployment either; E6 is used instead.
- Membership-inference and other empirical privacy attacks.
