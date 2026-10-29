"""How much does the TON-IoT split inflate centralized accuracy?

Compares three splits with the same centralized classifiers:
  legacy  : the split used in the rejected manuscript (duplicates across train/test)
  dedup   : data_clean/toniot (exact duplicates removed before a random split)
  srcip   : deduplicated rows, split by source IP (test IPs never seen in training)

Writes reports/split_diagnostic_toniot.json.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from prepare_clean import (CONFIGS, RANDOM_STATE, deduplicate, encode,  # noqa: E402
                           fit_transform_train_only, select_columns_train_only, strip_columns)

LEGACY_DIR = os.path.join(os.environ.get("FEDCSSL_LEGACY_ROOT", "legacy"), "processed_toniot")


def load_npy(d):
    return [np.load(os.path.join(d, f"{k}.npy")) for k in ("X_train", "y_train", "X_test", "y_test")]


def srcip_split(test_frac=0.2, tries=2000):
    cfg = CONFIGS["toniot"]
    raw = pd.read_csv(cfg["raw"], low_memory=False)
    ip = raw["src_ip"].values
    df = encode(strip_columns(raw, cfg))
    df["_ip"] = ip
    df, _ = deduplicate(df)  # _ip is part of the key, so only same-source copies merge
    rng = np.random.default_rng(RANDOM_STATE)
    ips = df["_ip"].unique()
    # Pick a held-out IP set whose share of each class is close to test_frac.
    best, best_gap = None, np.inf
    for _ in range(tries):
        test_ips = set(rng.choice(ips, rng.integers(2, len(ips) // 2), replace=False))
        m = df["_ip"].isin(test_ips)
        share = [m[df["label"] == c].mean() for c in (0, 1)]
        gap = sum(abs(s - test_frac) for s in share)
        if gap < best_gap:
            best, best_gap = test_ips, gap
    m = df["_ip"].isin(best)
    train, test = df[~m].drop(columns="_ip"), df[m].drop(columns="_ip")
    feats = select_columns_train_only(train)
    Xtr, Xte = fit_transform_train_only(train, test, feats)
    info = {"test_ips": sorted(best), "test_share_normal": float(m[df.label == 0].mean()),
            "test_share_attack": float(m[df.label == 1].mean())}
    return [Xtr, train["label"].values, Xte, test["label"].values], info


def evaluate(split):
    Xtr, ytr, Xte, yte = split
    out = {"n_train": int(len(ytr)), "n_test": int(len(yte)),
           "test_attack_frac": float(np.mean(yte))}
    models = {"logreg": LogisticRegression(max_iter=2000),
              "hgb": HistGradientBoostingClassifier(random_state=RANDOM_STATE)}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        out[name] = {"f1": float(f1_score(yte, p > 0.5)), "auc": float(roc_auc_score(yte, p))}
    return out


if __name__ == "__main__":
    results = {"legacy": evaluate(load_npy(LEGACY_DIR)),
               "dedup": evaluate(load_npy("data_clean/toniot"))}
    split, info = srcip_split()
    results["srcip"] = evaluate(split)
    results["srcip"]["split_info"] = info
    with open("reports/split_diagnostic_toniot.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
