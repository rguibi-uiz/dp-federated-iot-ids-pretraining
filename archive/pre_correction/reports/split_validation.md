# Split validation

| Check | Result | Evidence |
|---|---|---|
| Test rows absent from training (final and raw features) | pass, 3 datasets | `tests/test_no_train_test_overlap.py` |
| Raw and final arrays row-aligned | pass | same file, `test_alignment` |
| Public ∩ private rows = ∅, public ∩ private source IPs = ∅ (seeds 300–309) | pass, 3 datasets × 10 seeds | `tests/test_machine_disjointness.py` |
| Fast source-IP search selects the same pools as the original | 40/40 seeds identical | same file + one-off full check |
| Public preprocessing independent of private rows | pass (perturbation test) | `tests/test_preprocessing_privacy.py` |
| Determinism of partitions and splits | pass | `tests/test_dataset_determinism.py` |

Not achieved: **three-way machine-disjoint public / private / test splits.** The test set is the original random
split, so test machines overlap with public and private machines. Edge-IIoTset normal traffic comes from 8 source
addresses and Bot-IoT attacks from 4 machines, which makes a meaningful three-way split difficult; disclosed as a
limitation.
