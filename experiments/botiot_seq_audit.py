"""Bot-IoT `seq` audit (exploratory diagnostic; no federated training). Writes reports/final_privacy_audit/botiot_seq_audit.json.

Part 1 (raw files): how `seq` relates to record order (pkSeqID, stime), to files, to attack periods and to source hosts.
Part 2 (cleaned benchmark): `seq` by class, by source IP, and the within-host separability for the attacker hosts that
also send benign traffic.
    FEDCSSL_RAW_ROOT=... python experiments/botiot_seq_audit.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RAW = os.environ.get("FEDCSSL_RAW_ROOT", "data/raw")
files = sorted(glob.glob(os.path.join(RAW, "bot_iot_full", "*.csv")), key=lambda f: int(os.path.basename(f)[5:-4]))
out = {"raw": [], "clean": {}}
for f in files[:3] + files[-2:]:
    df = pd.read_csv(f, usecols=lambda c: c.strip() in ("pkSeqID", "stime", "seq", "saddr", "attack", "category"),
                     low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    r = {"file": os.path.basename(f), "rows": len(df), "seq_min": int(df.seq.min()), "seq_max": int(df.seq.max()),
         "unique_seq_frac": float(df.seq.nunique() / len(df)),
         "spearman_seq_stime": float(spearmanr(df.seq, df.stime).correlation),
         "spearman_seq_pkSeqID": float(spearmanr(df.seq, df.pkSeqID).correlation),
         "attack_frac": float(df.attack.mean()),
         "seq_by_class_median": {int(k): float(v) for k, v in df.groupby("attack").seq.median().items()}}
    out["raw"].append(r)
    print(r)

d = "data_clean/botiot"
cols = json.load(open(f"{d}/raw_columns.json"))
j = cols.index("seq")
X = np.concatenate([np.load(f"{d}/Xraw_train.npy"), np.load(f"{d}/Xraw_test.npy")])[:, j]
y = np.concatenate([np.load(f"{d}/y_train.npy"), np.load(f"{d}/y_test.npy")])
g = np.concatenate([np.load(f"{d}/g_train.npy"), np.load(f"{d}/g_test.npy")])
a = roc_auc_score(y, X)
out["clean"]["single_feature_auc"] = float(max(a, 1 - a))
q = np.quantile(X, [0, .25, .5, .75, 1])
out["clean"]["quantiles_by_class"] = {int(c): [float(v) for v in np.quantile(X[y == c], [0, .25, .5, .75, 1])] for c in (0, 1)}
within = {}
for ip in np.unique(g):
    m = g == ip
    if len(np.unique(y[m])) == 2 and m.sum() >= 100:
        aa = roc_auc_score(y[m], X[m])
        within[ip] = {"rows": int(m.sum()), "attack": int(y[m].sum()), "auc_seq": float(max(aa, 1 - aa))}
out["clean"]["within_host_auc"] = within
ben_only = [ip for ip in np.unique(g) if y[g == ip].max() == 0]
out["clean"]["benign_only_hosts"] = len(ben_only)
json.dump(out, open("reports/final_privacy_audit/botiot_seq_audit.json", "w"), indent=1)
print(json.dumps(out["clean"], indent=1))
