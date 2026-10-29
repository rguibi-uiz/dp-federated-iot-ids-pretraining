# Machine-disjoint evaluation: split design (protocol machine-disjoint-v1)

Code: `experiments/machine_disjoint/split.py`; manifest: `experiments/machine_disjoint/split_manifest.json`; tests: `tests/machine_disjoint/test_group_disjointness.py`.

## Pipeline
Fixed benchmark (`data_clean/<ds>`, train+test pooled) → keep rows with an attributable IPv4 source → group partition (public / private / test) → remove label-derived columns (Bot-IoT `subcategory `) → fit column selection, median imputation and standardization **on the public partition only** → transform the private and test partitions → public pretraining / private federated training → final-round evaluation on the test partition.

## What is outside the evaluation's control (benchmark construction, category A)
`prepare_clean.py` removed exact duplicates and conflicting-label vectors over the **whole** dataset and balanced the classes, before any split. This is the same fixed benchmark as in the paper. Global deduplication used rows of the future test hosts: when a feature vector occurred at several hosts, one copy was kept. This changes the evaluation target slightly (repeated identical flows are counted once), but it involves no model, threshold or statistic fitted on test data. Re-deriving the benchmark split-first from the raw CSVs was not done; this is stated as a limitation. Class balance (≈50% attacks) is a benchmark property, not deployment prevalence.

## Leakage-safe experimental preprocessing (category B)
- Column filter (>50% missing or constant), medians, means and standard deviations: public rows only. This is tested by perturbing private and test rows.
- No threshold is tuned (argmax decision, as in the paper). No checkpoint selection (round 30 released). σ is calibrated from the declared client sizes and the data-independent selection schedule.
- Cross-partition duplicates in model-input space (after column selection) are **kept** in the primary analysis and counted (fixed rule): TON-IoT 4.5–7.0% of test rows, Bot-IoT 0%.

## Assignment rule (deterministic, label-aware, fixed before training)
- Major attackers = groups with ≥1000 attack rows: TON-IoT `.30`, `.31`, `.32`; Bot-IoT `.147`–`.150`. Outer split *k* holds out major *k* (sorted by address), so each major attacker is tested exactly once.
- TON-IoT public pool = every other attack-containing group (`.193`, `.33`, `.34`, `.36`, `.37`, `.38`, `.39`, `.1`, `.169`), the same in all splits. Private = the other two majors.
- Bot-IoT public pool = major *(k+1) mod 4*. Private = the remaining two majors.
- Remaining groups are shuffled with `default_rng(20261029 + k)`, then filled greedily into the test set until it holds ≥25% of their benign rows, then (Bot-IoT) into the public pool until ≥10%, and the rest go to private. Group granularity makes the realized shares overshoot; they are recorded below.
- Group selection uses per-group class counts. It is a constrained benchmark-construction decision, **not** label-independent. No split was regenerated, and none will be regenerated after training.

## Realized splits
| Dataset | Split | Test attacker | Groups pub/priv/test | Public benign/attack | Private benign/attack | Test benign/attack (attack share) | Row shares pub/priv/test | Test rows also in training |
|---|---|---|---|---|---|---|---|---|
| toniot | 0 | 192.168.1.30 | 9/19/5 | 2186/1338 | 13015/11567 | 6166/10911 (0.64) | 0.08/0.54/0.38 | 887 (5.2%) |
| toniot | 1 | 192.168.1.31 | 9/18/6 | 2186/1338 | 14168/14290 | 5013/8188 (0.62) | 0.08/0.63/0.29 | 925 (7.0%) |
| toniot | 2 | 192.168.1.32 | 9/18/6 | 2186/1338 | 12756/19099 | 6425/3379 (0.34) | 0.08/0.71/0.22 | 442 (4.5%) |
| botiot | 0 | 192.168.100.147 | 3/10/5 | 1942/2323 | 3518/4802 | 3902/2415 (0.38) | 0.23/0.44/0.33 | 0 (0.0%) |
| botiot | 1 | 192.168.100.148 | 4/10/4 | 1914/2367 | 4070/4850 | 3378/2323 (0.41) | 0.23/0.47/0.30 | 0 (0.0%) |
| botiot | 2 | 192.168.100.149 | 8/8/2 | 1826/2424 | 5129/4739 | 2407/2377 (0.50) | 0.22/0.52/0.25 | 0 (0.0%) |
| botiot | 3 | 192.168.100.150 | 2/7/9 | 3382/2415 | 2111/4691 | 3869/2434 (0.39) | 0.31/0.36/0.33 | 0 (0.0%) |

- toniot split 0: public ['192.168.1.1', '192.168.1.169', '192.168.1.193', '192.168.1.33', '192.168.1.34', '192.168.1.36', '192.168.1.37', '192.168.1.38', '192.168.1.39']; test ['192.168.1.103', '192.168.1.190', '192.168.1.195', '192.168.1.30', '199.115.158.193']
- toniot split 1: public ['192.168.1.1', '192.168.1.169', '192.168.1.193', '192.168.1.33', '192.168.1.34', '192.168.1.36', '192.168.1.37', '192.168.1.38', '192.168.1.39']; test ['172.17.0.5', '172.17.0.7', '192.168.1.152', '192.168.1.186', '192.168.1.31', '192.168.1.49']
- toniot split 2: public ['192.168.1.1', '192.168.1.169', '192.168.1.193', '192.168.1.33', '192.168.1.34', '192.168.1.36', '192.168.1.37', '192.168.1.38', '192.168.1.39']; test ['192.168.1.133', '192.168.1.180', '192.168.1.190', '192.168.1.250', '192.168.1.32', '192.168.1.6']
- botiot split 0: public ['192.168.100.148', '192.168.100.46', '192.168.100.6']; test ['192.168.100.1', '192.168.100.147', '192.168.100.27', '192.168.100.55', '192.168.100.7']
- botiot split 1: public ['192.168.100.1', '192.168.100.149', '192.168.100.46', '192.168.100.55']; test ['118.215.114.65', '13.236.113.69', '192.168.100.148', '192.168.100.7']
- botiot split 2: public ['13.236.113.69', '192.168.100.150', '192.168.100.27', '192.168.100.46', '192.168.100.55', '35.162.156.78', '52.35.21.241', '52.64.239.193']; test ['192.168.100.149', '192.168.100.3']
- botiot split 3: public ['192.168.100.147', '192.168.100.7']; test ['13.236.113.69', '192.168.100.150', '192.168.100.27', '192.168.100.3', '192.168.100.46', '192.168.100.6', '35.162.156.78', '52.35.21.241', '52.64.239.193']

Every intersection of the public, private and test group sets is empty in all 7 splits (test `test_three_way_disjoint_and_complete`). Every partition has ≥100 rows of each class.

## Restrictions
1. Source IPv4 ≠ physical device. IPv6 traffic (TON-IoT 2,185 rows, Bot-IoT 177 rows, all benign) is excluded because flow records cannot link it to the IPv4 address of the same host.
2. Each test set has one attacker address. TON-IoT attack families differ by attacker (`.32`: scanning/xss only), so split-to-split differences mix host shift with attack-family shift.
3. Few benign test hosts (TON-IoT 4–5, Bot-IoT 1–8). The 3 (TON-IoT) and 4 (Bot-IoT) outer splits are the independent units, and they share training hosts.
4. Test class shares (0.34–0.64) come from the held-out groups, not from a deployment.
