"""Machine-overlap matrix for the source-IP public pools (seeds 300-309): public, private and test machines.
Writes reports/final_audit/machine_overlap.csv."""
import csv
import sys

import numpy as np

sys.path.insert(0, ".")
from fedcssl.public import split_public_private  # noqa: E402

rows = []
for ds in ("edgeiiot", "toniot", "botiot"):
    y, g = np.load(f"data_clean/{ds}/y_train.npy"), np.load(f"data_clean/{ds}/g_train.npy")
    yt, gt = np.load(f"data_clean/{ds}/y_test.npy"), np.load(f"data_clean/{ds}/g_test.npy")
    T = set(gt)
    for seed in range(300, 310):
        pub, priv = split_public_private(ds, y, np.random.default_rng(seed), 0.2, "srcip")
        P, Q = set(g[pub]), set(g[priv])
        test_rows_on_public = np.isin(gt, list(P)).mean()
        test_rows_on_private = np.isin(gt, list(Q)).mean()
        rows.append({"dataset": ds, "seed": seed, "public_machines": len(P), "private_machines": len(Q),
                     "test_machines": len(T), "public_and_private": len(P & Q), "public_and_test": len(P & T),
                     "private_and_test": len(Q & T), "test_rows_from_public_machines": round(float(test_rows_on_public), 4),
                     "test_rows_from_private_machines": round(float(test_rows_on_private), 4),
                     "test_rows_from_unseen_machines": round(float(1 - test_rows_on_public - test_rows_on_private), 4),
                     "public_rows": len(pub), "public_attack_frac": round(float(y[pub].mean()), 3)})
with open("reports/final_audit/machine_overlap.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for ds in ("edgeiiot", "toniot", "botiot"):
    r = [x for x in rows if x["dataset"] == ds]
    m = lambda k: np.mean([x[k] for x in r])
    print(f"{ds}: public∩private={max(x['public_and_private'] for x in r)}; machines public/private/test "
          f"{m('public_machines'):.1f}/{m('private_machines'):.1f}/{m('test_machines'):.0f}; "
          f"test rows from public machines {m('test_rows_from_public_machines'):.2%}, from private {m('test_rows_from_private_machines'):.2%}, unseen {m('test_rows_from_unseen_machines'):.2%}")
