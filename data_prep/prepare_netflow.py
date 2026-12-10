"""Revision R1, Part D (R1.4): clean the NetFlow-v3 versions of BoT-IoT and ToN-IoT (Luay et al., UQ) for the
cross-dataset public-pretraining test (reports/PREDECLARED_revision_r1.md, Part D, with the deviations below).

    python data_prep/prepare_netflow.py --name nf_botiot_v3 --csv <path>/NF-BoT-IoT-v3.csv

Steps (streamed in chunks; the files hold tens of millions of flows):
1. Drop identifiers: IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_SRC_PORT, L4_DST_PORT, FLOW_START_MILLISECONDS,
   FLOW_END_MILLISECONDS, DNS_QUERY_ID (a random transaction id); drop the multiclass column Attack; label = Label.
2. Exact duplicates (features + label) and feature vectors that occur with both labels are removed BEFORE any split.
   Benign flows are kept in full. Attack flows are sampled by a hash of their feature vector (all copies of a vector
   are in or out together), so deduplication and the ambiguity check stay exact on the retained attack vectors.
3. Class-balanced cleaned pool of up to POOL records per class (default_rng(2026)), written with the feature names.
Deviations from the plan (recorded in the response letter): NetFlow v3 instead of v2 (v2 was not obtainable in time
from the official repository; v3 is the same family, extended with timestamps that are dropped as identifiers);
DNS_QUERY_ID dropped as an identifier.
Output: data_netflow/<name>/{X.npy (float64 raw), y.npy, features.json, report.json}
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "FLOW_START_MILLISECONDS",
        "FLOW_END_MILLISECONDS", "DNS_QUERY_ID", "Attack"]
POOL = 40_000          # per class: private set (25k per class) and public draws both come from this pool
ATTACK_KEEP = 64      # default: 1 in 64 of the attack feature-hash space is retained before deduplication


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--chunk", type=int, default=2_000_000)
    ap.add_argument("--attack-keep", type=int, default=ATTACK_KEEP,
                    help="retain attack vectors whose feature hash %% K == 0 (1 = all; NF-ToN-IoT-v3 needs 1)")
    a = ap.parse_args()
    header = [c.strip() for c in pd.read_csv(a.csv, nrows=0).columns]
    feats = [c for c in header if c not in DROP + ["Label"]]
    n_rows = {0: 0, 1: 0}
    benign, attack = {}, {}                       # feature-hash -> (row, set of labels seen)
    labels_by_hash = {}
    for chunk in pd.read_csv(a.csv, chunksize=a.chunk, low_memory=False):
        chunk.columns = [c.strip() for c in chunk.columns]
        y = chunk["Label"].astype(int).to_numpy()
        X = chunk[feats].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
        for c in (0, 1):
            n_rows[c] += int((y == c).sum())
        keep_attack = (h % a.attack_keep) == 0
        sel = (y == 0) | keep_attack              # all benign; attacks whose feature hash is retained
        for row, hh, lab in zip(X[sel], h[sel], y[sel]):
            labels_by_hash.setdefault(int(hh), set()).add(int(lab))
            (benign if lab == 0 else attack).setdefault(int(hh), row)
        print(f"{sum(n_rows.values()):,} rows read; distinct benign {len(benign):,}, retained distinct attack {len(attack):,}", flush=True)
    ambiguous = {hh for hh, labs in labels_by_hash.items() if len(labs) > 1}
    # an ambiguous vector is removed only if both labels were observed within the retained hash space
    amb_ret = {hh for hh in ambiguous if (hh % a.attack_keep) == 0}
    ben = np.array([r for hh, r in benign.items() if hh not in amb_ret])
    att = np.array([r for hh, r in attack.items() if hh not in amb_ret])
    rng = np.random.default_rng(2026)
    nb, na = min(POOL, len(ben)), min(POOL, len(att))
    n = min(nb, na)
    ben, att = ben[rng.permutation(len(ben))[:n]], att[rng.permutation(len(att))[:n]]
    X = np.vstack([ben, att])
    y = np.r_[np.zeros(n, np.int64), np.ones(n, np.int64)]
    perm = rng.permutation(len(y))
    out = os.path.join("data_netflow", a.name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "X.npy"), X[perm])
    np.save(os.path.join(out, "y.npy"), y[perm])
    json.dump(feats, open(os.path.join(out, "features.json"), "w"), indent=1)
    rep = dict(source=os.path.basename(a.csv), rows_benign=n_rows[0], rows_attack=n_rows[1],
               distinct_benign=len(benign), distinct_attack_retained=len(attack),
               attack_hash_share=1 / a.attack_keep, ambiguous_removed_retained_space=len(amb_ret),
               per_class=n, features=len(feats), dropped=DROP)
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
