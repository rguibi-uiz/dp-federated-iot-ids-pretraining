"""Centralized diagnostic of the Bot-IoT `subcategory ` leak on the paper's original random split
(data_clean/botiot, raw features, train-fitted median imputation). Not part of the machine-disjoint protocol.

    python experiments/machine_disjoint/leak_diagnostic.py  # writes results/machine_disjoint/botiot_leak_diagnostic.json
"""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler

d = "data_clean/botiot"
cols = json.load(open(f"{d}/raw_columns.json"))
Xtr, Xte = np.load(f"{d}/Xraw_train.npy"), np.load(f"{d}/Xraw_test.npy")
ytr, yte = np.load(f"{d}/y_train.npy"), np.load(f"{d}/y_test.npy")
keep = (np.isnan(Xtr).mean(0) <= 0.5)
med = np.nanmedian(Xtr[:, keep], 0)
fill = lambda X: np.where(np.isnan(X[:, keep]), med, X[:, keep])
names = [c for c, k in zip(cols, keep) if k]
out = {}
for label, use in (("with_subcategory", names), ("without_subcategory", [c for c in names if c != "subcategory "])):
    j = [names.index(c) for c in use]
    A, B = fill(Xtr)[:, j], fill(Xte)[:, j]
    res = {}
    for mname, model in (("hgb", HistGradientBoostingClassifier(random_state=0)),
                         ("logreg", LogisticRegression(max_iter=2000))):
        if mname == "logreg":
            sc = StandardScaler().fit(A); A2, B2 = sc.transform(A), sc.transform(B)
        else:
            A2, B2 = A, B
        model.fit(A2, ytr)
        p = model.predict_proba(B2)[:, 1]
        res[mname] = {"auc": float(roc_auc_score(yte, p)), "f1": float(f1_score(yte, p >= 0.5))}
    out[label] = res
json.dump(out, open("results/machine_disjoint/botiot_leak_diagnostic.json", "w"), indent=1)
print(json.dumps(out, indent=1))
