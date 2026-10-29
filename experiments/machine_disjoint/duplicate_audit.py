"""Cross-partition duplicate audit (no training): test rows whose model-input vector (after the public-fitted
preprocessing) also occurs in the public or private partition. Fixed rule (protocol v1): such rows are kept
in the primary analysis and only counted here.

    python experiments/machine_disjoint/duplicate_audit.py   # writes results/machine_disjoint/duplicate_audit.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedcssl.public import fit_public_preprocessing  # noqa: E402
from split import EXCLUDED_COLUMNS, MANIFEST, load_pooled, partition_indices  # noqa: E402

out = {}
for ds, d in json.load(open(MANIFEST))["datasets"].items():
    Xraw, y, g, cols = load_pooled(ds)
    Xraw = Xraw[:, [i for i, c in enumerate(cols) if c not in EXCLUDED_COLUMNS[ds]]]
    for s in d["splits"]:
        idx = partition_indices(g, s)
        z, keep = fit_public_preprocessing(Xraw[idx["public"]])
        rows = lambda p: {r.tobytes() for r in z(Xraw[idx[p]])}
        train = rows("public") | rows("private")
        Xt = z(Xraw[idx["test"]])
        dup = np.array([r.tobytes() in train for r in Xt])
        yt = y[idx["test"]]
        out[f"{ds}/split{s['k']}"] = {"test_rows": int(len(yt)), "n_features": int(keep.sum()),
                                      "test_rows_in_train": int(dup.sum()), "frac": float(dup.mean()),
                                      "benign_dups": int(dup[yt == 0].sum()), "attack_dups": int(dup[yt == 1].sum())}
        print(ds, s["k"], out[f"{ds}/split{s['k']}"])
json.dump(out, open("results/machine_disjoint/duplicate_audit.json", "w"), indent=1)
