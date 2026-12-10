"""Revision R1 (reporting correction of 2026-12-10): rule P bounds the FPR on the calibration half only. This script
reports, per run, the calibration-half and evaluation-half FPR at the rule-P threshold, from stored scores (no
retraining), and how many exceedances disappear when flows tied exactly at the threshold are excluded.
Writes reports/revision_r1/rule_p_fpr.json"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "revision_r1"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "machine_disjoint"))
os.chdir(ROOT)
import stats as S  # noqa: E402
from scripts.regenerate_table10 import METHODS, OUT, SETTINGS  # noqa: E402
from split import MANIFEST, load_pooled, partition_indices  # noqa: E402


def one(s, y, V, T, ds):
    t = S.threshold_fpr(s[V], y[V])
    bv, bt = s[V][y[V] == 0], s[T][y[T] == 0]
    return (float((bv >= t).mean()), float((bt >= t).mean()), float((bt > t).mean()), ds)


def main():
    res = {"benchmark": [], "unseen": []}
    for root, setting, _, _, seeds in SETTINGS:
        ds = setting.split("_")[0]
        y = np.load(f"data_clean/{ds}/y_test.npy")
        V, T = S.halves(ds)
        for m in METHODS:
            for k in seeds:
                res["benchmark"].append(one(np.load(f"{OUT}/{root}/{setting}/{m}/seed_{k}_scores32.npy").astype(np.float64), y, V, T, ds))
    man = json.load(open(MANIFEST))["datasets"]
    for ds, d in man.items():
        _, yall, g, _ = load_pooled(ds)
        for sp in d["splits"]:
            y = yall[partition_indices(g, sp)["test"]]
            V, T = S.halves(f"md_{ds}_split{sp['k']}")
            for m in METHODS:
                for k in range(500, 505):
                    z = np.load(f"results/machine_disjoint/runs/{ds}/split{sp['k']}/{m}/seed_{k}.npz")
                    res["unseen"].append(one(z["scores"].astype(np.float64), y, V, T, ds))
    out = {}
    for key, v in res.items():
        a = np.array([x[:3] for x in v])
        exc = a[:, 1] > 0.01
        out[key] = dict(runs=len(v), max_fpr_cal=float(a[:, 0].max()), exceed=int(exc.sum()),
                        exceed_without_exact_ties=int((a[exc, 2] > 0.01).sum()), median_fpr_eval=float(np.median(a[:, 1])),
                        max_fpr_eval=float(a[:, 1].max()),
                        max_by_dataset={ds: float(max(x[1] for x in v if x[3] == ds)) for ds in sorted({x[3] for x in v})})
    json.dump(out, open("reports/revision_r1/rule_p_fpr.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
