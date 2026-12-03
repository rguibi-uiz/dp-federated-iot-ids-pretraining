"""Revision R1, Part B: split every test set once, stratified by class, into a calibration half V and an
evaluation half T (reports/PREDECLARED_revision_r1.md). Written before any threshold is computed.

    python scripts/revision_r1/threshold_split.py
Output: reports/revision_r1/threshold_split.npz with keys <dataset>_V / <dataset>_T and, for the unseen-host
evaluation, md_<dataset>_split<k>_V / _T (indices into that outer split's test set).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "machine_disjoint"))
os.chdir(ROOT)


def halves(y, seed):
    rng = np.random.default_rng(seed)
    V, T = [], []
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0])
        V.append(idx[: len(idx) // 2])
        T.append(idx[len(idx) // 2:])
    return np.sort(np.concatenate(V)), np.sort(np.concatenate(T))


def main():
    out = {}
    for ds in ("edgeiiot", "toniot", "botiot"):
        y = np.load(f"data_clean/{ds}/y_test.npy")
        out[f"{ds}_V"], out[f"{ds}_T"] = halves(y, 2026)
    from split import MANIFEST, load_pooled, partition_indices
    man = json.load(open(MANIFEST))["datasets"]
    for ds, d in man.items():
        _, y, g, _ = load_pooled(ds)
        for s in d["splits"]:
            yt = y[partition_indices(g, s)["test"]]
            out[f"md_{ds}_split{s['k']}_V"], out[f"md_{ds}_split{s['k']}_T"] = halves(yt, 2026 + s["k"])
    os.makedirs("reports/revision_r1", exist_ok=True)
    np.savez_compressed("reports/revision_r1/threshold_split.npz", **out)
    for k, v in out.items():
        print(k, len(v))


if __name__ == "__main__":
    main()
