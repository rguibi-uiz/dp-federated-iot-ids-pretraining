"""Revision R1 (reporting correction of 2026-12-10): single-feature separability of the cleaned NetFlow-v3 pools and
exact feature-vector overlap between them. Reads data_netflow/ only; no model is trained.
Writes reports/revision_r1/netflow_feature_scan.json"""
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)


def main():
    feats = json.load(open("data_netflow/nf_toniot_v3/features.json"))
    out, hashes = {}, {}
    for name in ("nf_toniot_v3", "nf_botiot_v3"):
        X, y = np.load(f"data_netflow/{name}/X.npy"), np.load(f"data_netflow/{name}/y.npy")
        X = np.where(np.isfinite(X), X, np.nan)
        hashes[name] = {np.nan_to_num(r, nan=-9e9).tobytes() for r in X}
        aucs = []
        for j, f in enumerate(feats):
            c = X[:, j]
            m = ~np.isnan(c)
            if m.sum() == 0 or np.ptp(c[m]) == 0:
                continue
            a = roc_auc_score(y[m], c[m])
            aucs.append((max(a, 1 - a), f))
        aucs.sort(reverse=True)
        out[name] = {"top_single_feature_auc": [{"feature": f, "auc": float(a)} for a, f in aucs[:5]], "records": int(len(y))}
    out["exact_vector_overlap"] = len(hashes["nf_toniot_v3"] & hashes["nf_botiot_v3"])
    json.dump(out, open("reports/revision_r1/netflow_feature_scan.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
