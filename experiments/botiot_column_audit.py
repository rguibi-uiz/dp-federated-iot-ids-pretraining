"""Correction v1: column audit of the corrected Bot-IoT data (value purity, single-feature AUC) and a centralized
sensitivity diagnostic for `seq`. No federated training; not used to select any experiment.

    python experiments/botiot_column_audit.py   # writes reports/botiot_column_audit.json
"""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

d = "data_clean/botiot"
cols = json.load(open(f"{d}/raw_columns.json"))
Xtr, Xte = np.load(f"{d}/Xraw_train.npy"), np.load(f"{d}/Xraw_test.npy")
ytr, yte = np.load(f"{d}/y_train.npy"), np.load(f"{d}/y_test.npy")
audit = []
for j, c in enumerate(cols):
    v = Xtr[:, j]
    m = ~np.isnan(v)
    row = {"column": c, "missing_frac": float(1 - m.mean()), "unique": int(len(np.unique(v[m])))}
    if m.mean() >= 0.5 and row["unique"] > 1:
        f = np.where(m, v, np.nanmedian(v))
        a = roc_auc_score(ytr, f)
        u, inv = np.unique(f, return_inverse=True)
        pos, n = np.bincount(inv, weights=ytr, minlength=len(u)), np.bincount(inv, minlength=len(u))
        row.update(single_feature_auc=float(max(a, 1 - a)), value_purity=float(((pos == 0) | (pos == n))[inv].mean()))
    audit.append(row)
audit.sort(key=lambda r: -r.get("single_feature_auc", 0))

keep = np.isnan(Xtr).mean(0) <= 0.5
names = [c for c, k in zip(cols, keep) if k]
med = np.nanmedian(Xtr[:, keep], 0)
fill = lambda X: np.where(np.isnan(X[:, keep]), med, X[:, keep])
sens = {}
for label, use in (("all_features", names), ("without_seq", [c for c in names if c != "seq"])):
    j = [names.index(c) for c in use]
    A, B = fill(Xtr)[:, j], fill(Xte)[:, j]
    sc = StandardScaler().fit(A)
    res = {}
    for mname, model, a2, b2 in (("hgb", HistGradientBoostingClassifier(random_state=0), A, B),
                                 ("logreg", LogisticRegression(max_iter=2000), sc.transform(A), sc.transform(B))):
        model.fit(a2, ytr)
        p = model.predict_proba(b2)[:, 1]
        res[mname] = {"auc": float(roc_auc_score(yte, p)), "f1": float(f1_score(yte, p >= 0.5))}
    sens[label] = res
out = {"columns": audit, "seq_sensitivity": sens}
json.dump(out, open("reports/botiot_column_audit.json", "w"), indent=1)
for r in audit[:8]:
    print(r)
print(json.dumps(sens, indent=1))
