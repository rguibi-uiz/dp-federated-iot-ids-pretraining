# Pretraining for differentially private federated intrusion detection in IoT

Code, pre-declared test plans, automated tests and per-run results for the article

> R. Arjdal, Y. Asimi, A. Asimi and L. Oumouss, *Pretraining for Differentially Private Federated
> Intrusion Detection in IoT: A Leakage-Controlled Evaluation*, Journal of Cybersecurity and Privacy
> (MDPI). The full citation and DOI will be added on publication.

The study asks whether pretraining helps federated intrusion detection trained with record-level
differential privacy (DP-SGD, Opacus) on cleaned versions of Edge-IIoTset, TON-IoT and Bot-IoT, and
on the NetFlow-v3 versions of ToN-IoT and BoT-IoT. It compares self-supervised pretraining on client
data, supervised and contrastive pretraining on public data, and the public model alone.

## Pre-declared test plans (Table 6 of the article)

Each plan was committed before the first run of its test. The commit hashes and dates below are the
ones given in Table 6; dates are commit dates in UTC.

| Test (Table 6) | Plan file | Commit | Date (UTC) |
|---|---|---|---|
| Contrastive: 5% and 10% labels, warm-up 5 and 10 | `reports/PREDECLARED_followup.md` | `2de152e` | 2026-10-27 09:49 |
| Contrastive warm-up 5, 5% labels | `reports/PREDECLARED_confirmatory.md` | `3b7b193` | 2026-10-27 10:24 |
| Public contrastive vs. scratch (pilot) | `reports/PREDECLARED_public_pilot.md` | `126b657` | 2026-10-27 11:01 |
| Public supervised vs. scratch | `reports/PREDECLARED_public_confirmatory.md` | `36e1b3a` | 2026-10-27 11:19 |
| Public from other machines | `reports/PREDECLARED_public_srcip.md` | `8995629` | 2026-10-27 14:56 |
| Unseen source hosts | `experiments/machine_disjoint/PREDECLARED_MACHINE_DISJOINT.md` | `96a14dc` | 2026-10-29 13:09 |
| Revision experiments (five rows) | `reports/PREDECLARED_revision_r1.md` | `0991dd7` | 2026-12-03 13:31 |

To inspect a plan as committed and the files its commit added:

```bash
git show --stat 0991dd7
TZ=UTC git log -1 --date=format-local:'%Y-%m-%d %H:%M' --format='%h %cd %s' 0991dd7
git show 0991dd7:reports/PREDECLARED_revision_r1.md
```

Commit dates are recorded by Git on the committing machine. The decision files that apply each
plan's rule (`reports/*_decision*.md`, `reports/revision_r1/`) were committed after the
corresponding plan.

## Layout

```
data_prep/      dataset cleaning, deduplication and splits
src/, fedcssl/  models, federated training, DP-SGD and privacy accounting
run_*.py/.sh    experiment runners; evaluate_*.py, analyze_*.py: decisions and analyses
experiments/    unseen-host (machine-disjoint) evaluation and audits
scripts/        revision analyses (scripts/revision_r1/) and helpers
outputs_*/, results/   per-run results used in the article
reports/        pre-declared plans, decision reports, data-cleaning and provenance reports
archive/        superseded outputs, kept for the correction history (Appendix B of the article)
paper/          LaTeX source; tables and figures are generated from the committed results
tests/          automated tests of the data pipeline, privacy accounting and reported numbers
```

## Reproducing

The article will be available at its DOI. To build the manuscript from the source, run `./build.sh`
in `paper/`.


See [REPRODUCE.md](REPRODUCE.md). The raw datasets are not redistributed; obtain them from their
authors and check the hashes in `reports/final_audit/dataset_provenance.md`.

Environment: the pinned packages in `requirements-lock.txt` (PyTorch, Opacus 1.5.4).
Run the tests with `python -m pytest -q`.

## History

The repository keeps its complete Git history, including earlier development of the study and
outputs that were later corrected; the corrections are described in Appendix B of the article, and
the superseded outputs are under `archive/`.

## Licence

Code: MIT License (`LICENSE`). Results, reports, plans and manuscript source: CC BY 4.0
(`LICENSE-results.md`). The MDPI template files and the raw datasets are not covered.
