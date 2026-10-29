"""Leakage-aware preprocessing for Bot-IoT, TON-IoT and Edge-IIoTset (binary task).

Differences from legacy/prepare_*.py:
  1. Exact duplicate rows (same features and label) are removed BEFORE the split,
     so no test record can be a copy of a training record.
  2. Feature vectors that occur with both labels are dropped (ambiguous).
  3. Column filtering, median imputation and scaling are fitted on the training
     split only.
  4. The output is checked for exact train/test overlap and near-duplicates,
     and a report is written to reports/data_cleaning_<dataset>.json.

Usage:
    python data_prep/prepare_clean.py --dataset botiot|toniot|edgeiiot|all
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

RAW_ROOT = os.environ.get("FEDCSSL_RAW_ROOT", "data/raw")
LEGACY_PROCESSED = os.environ.get("FEDCSSL_LEGACY_ROOT", "legacy")
OUT_ROOT = os.environ.get("CLEAN_OUT", "data_clean")
REPORT_DIR = "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MISSING_MARKERS = ["-", " ", "", "NaN", "nan", "None", "none"]

CONFIGS = {
    "botiot": {
        "raw": os.path.join(RAW_ROOT, "bot_iot_full", "*.csv"),
        "label_col": "attack",
        "drop_cols": ["pkSeqID", "stime", "ltime", "saddr", "daddr", "sport", "dport",
                      "category", "subcategory"],
        "max_per_class": 50000,
        "attack_per_file": 3000,
        "legacy_dir": "processed_botiot",
        "group_col": "saddr",
    },
    "toniot": {
        "raw": os.path.join(RAW_ROOT, "toniots", "train_test_network.csv"),
        "label_col": "label",
        "drop_cols": ["src_ip", "dst_ip", "src_port", "dst_port", "ts", "flow_id", "type"],
        "max_per_class": 200000,
        "legacy_dir": "processed_toniot",
        "group_col": "src_ip",  # saved as g_train/g_test.npy, never used as a feature
    },
    "edgeiiot": {
        "raw": os.path.join(RAW_ROOT, "Edge-IIoTset dataset", "Selected dataset for ML and DL",
                            "ML-EdgeIIoT-dataset.csv"),
        "label_col": "Attack_label",
        "drop_cols": ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4",
                      "arp.dst.proto_ipv4", "http.file_data", "http.request.full_uri",
                      "http.request.uri.query", "http.referer", "icmp.transmit_timestamp",
                      "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port",
                      "mqtt.msg", "Attack_type"],
        "max_per_class": 50000,
        "legacy_dir": "processed_edgeiiot",
        "group_col": "ip.src_host",
    },
}


# Columns that encode the target (binary label, attack category or subcategory). Matched after header
# normalization (strip + lower case), because Bot-IoT's raw header spells "subcategory " with a trailing space,
# which let that column through the drop list in the first version of this script (correction v1).
TARGET_COLUMNS = {"botiot": ["attack", "category", "subcategory"], "toniot": ["label", "type"],
                  "edgeiiot": ["Attack_label", "Attack_type"]}


def normalize(name):
    return str(name).strip().lower()


def assert_no_target_columns(name, columns):
    bad = {normalize(c) for c in columns} & {normalize(c) for c in TARGET_COLUMNS[name]}
    if bad:
        raise ValueError(f"{name}: target-derived columns among the features: {sorted(bad)}")


def strip_columns(df, cfg):
    """Binary label + identifier removal. Row-wise only, so safe before the split.
    Header names are stripped of surrounding whitespace first (correction v1)."""
    df.columns = [str(c).strip() for c in df.columns]
    if cfg.get("group_col"):
        df["_group"] = df[cfg["group_col"]].astype(str)
    df["label"] = (pd.to_numeric(df[cfg["label_col"]], errors="coerce").fillna(0) != 0).astype(int)
    drop = [c for c in cfg["drop_cols"] + [cfg["label_col"]] if c in df.columns and c != "label"]
    return df.drop(columns=drop)


def load_raw(name, cfg):
    if name == "botiot":
        # Normal traffic is rare in Bot-IoT: keep all of it, sample attacks per file.
        parts = []
        files = sorted(glob.glob(cfg["raw"]))
        for i, f in enumerate(files):
            df = strip_columns(pd.read_csv(f, low_memory=False), cfg)
            normal = df[df["label"] == 0]
            attack = df[df["label"] == 1]
            attack = attack.sample(min(cfg["attack_per_file"], len(attack)),
                                   random_state=RANDOM_STATE)
            parts.append(pd.concat([normal, attack]))
            print(f"  [{i + 1}/{len(files)}] {os.path.basename(f)}: normal={len(normal)}")
        return pd.concat(parts, ignore_index=True)
    return strip_columns(pd.read_csv(cfg["raw"], low_memory=False), cfg)


def encode(df):
    """Numeric conversion / categorical codes. NaN is kept for train-only imputation.

    In categorical columns a marker such as "-" means "not applicable" (e.g. no DNS
    query on a non-DNS flow), so it is kept as its own category, as in the legacy code.
    """
    for col in df.columns:
        if col in ("label", "_group") or pd.api.types.is_numeric_dtype(df[col]):
            continue
        marker = df[col].isin(MISSING_MARKERS) | df[col].isna()
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0.5 * (~marker).sum():
            df[col] = converted
        else:
            df[col] = df[col].fillna("<none>").replace(MISSING_MARKERS, "<none>")
            df[col] = df[col].astype(str).astype("category").cat.codes
    return df.replace([np.inf, -np.inf], np.nan)


def deduplicate(df):
    feats = [c for c in df.columns if c not in ("label", "_group")]
    n0 = len(df)
    df = df.drop_duplicates(subset=feats + ["label"])  # the group id is not part of the key
    n_exact = n0 - len(df)
    # Feature vectors seen with both labels are ambiguous: drop every copy.
    conflict = df.duplicated(subset=feats, keep=False)
    n_conflict = int(conflict.sum())
    df = df[~conflict]
    return df.reset_index(drop=True), {"rows_before_dedup": n0,
                                       "exact_duplicates_removed": int(n_exact),
                                       "conflicting_label_rows_removed": n_conflict,
                                       "rows_after_dedup": len(df)}


def balance(df, max_per_class):
    normal, attack = df[df["label"] == 0], df[df["label"] == 1]
    n = min(len(normal), len(attack), max_per_class)
    data = pd.concat([normal.sample(n, random_state=RANDOM_STATE),
                      attack.sample(n, random_state=RANDOM_STATE)])
    return data.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True), {
        "normal_available": len(normal), "attack_available": len(attack), "per_class": n}


def select_columns_train_only(train):
    feats = [c for c in train.columns if c not in ("label", "_group")]
    missing = train[feats].isna().mean()
    return [c for c in feats if missing[c] <= 0.5 and train[c].nunique(dropna=True) > 1]


def rededup_after_selection(train, test, feats):
    """Dropping columns can make distinct rows identical: deduplicate again on the kept
    features, then remove test rows whose feature vector also occurs in train."""
    n_tr, n_te = len(train), len(test)

    def dedup_on(d):  # same rule as deduplicate(), keyed on the kept features; keeps all columns
        d = d[~d.duplicated(subset=feats + ["label"])]
        return d[~d.duplicated(subset=feats, keep=False)]

    train, test = dedup_on(train), dedup_on(test)
    key = lambda d: pd.util.hash_pandas_object(d[feats], index=False)
    test = test[~key(test).isin(set(key(train)))]
    return train, test, {"train_rows_removed": n_tr - len(train),
                         "test_rows_removed": n_te - len(test)}


def fit_transform_train_only(train, test, feats):
    medians = train[feats].median()
    scaler = StandardScaler().fit(train[feats].fillna(medians).values)
    Xtr = scaler.transform(train[feats].fillna(medians).values).astype(np.float32)
    Xte = scaler.transform(test[feats].fillna(medians).values).astype(np.float32)
    return Xtr, Xte


def overlap_stats(Xtr, Xte, rng):
    train_rows = {r.tobytes() for r in Xtr}
    exact = np.array([r.tobytes() in train_rows for r in Xte])
    idx = rng.choice(len(Xte), min(5000, len(Xte)), replace=False)
    dist, _ = NearestNeighbors(n_neighbors=1).fit(Xtr).kneighbors(Xte[idx])
    dist = dist.ravel()
    return exact, {"test_rows_exactly_in_train": int(exact.sum()),
                   "nn_dist_median": float(np.median(dist)),
                   "nn_frac_below_1e-3": float((dist < 1e-3).mean()),
                   "nn_frac_below_1e-2": float((dist < 1e-2).mean())}


def legacy_overlap(name):
    d = os.path.join(LEGACY_PROCESSED, CONFIGS[name]["legacy_dir"])
    Xtr, Xte = np.load(os.path.join(d, "X_train.npy")), np.load(os.path.join(d, "X_test.npy"))
    rows = {r.tobytes() for r in Xtr.astype(np.float32)}
    hit = sum(r.tobytes() in rows for r in Xte.astype(np.float32))
    return {"train": len(Xtr), "test": len(Xte),
            "unique_train_rows": int(len(np.unique(Xtr, axis=0))),
            "test_rows_exactly_in_train": int(hit), "test_overlap_frac": hit / len(Xte)}


def run(name):
    cfg = CONFIGS[name]
    print(f"\n=== {name} ===")
    raw = load_raw(name, cfg)
    print("  loaded:", raw.shape, raw["label"].value_counts().to_dict())
    df = encode(raw)
    df, dedup = deduplicate(df)
    print("  dedup:", dedup)
    data, bal = balance(df, cfg["max_per_class"])
    train, test = train_test_split(data, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                                   stratify=data["label"])
    feats = select_columns_train_only(train)
    train, test, rededup = rededup_after_selection(train, test, feats)
    print("  after column selection:", len(feats), "features", rededup)
    Xtr, Xte = fit_transform_train_only(train, test, feats)
    ytr, yte = train["label"].values.astype(np.int64), test["label"].values.astype(np.int64)

    # Distinct raw rows can still collide after median imputation: drop them from test.
    exact, ov = overlap_stats(Xtr, Xte, np.random.default_rng(RANDOM_STATE))
    Xte, yte = Xte[~exact], yte[~exact]
    ov["test_rows_removed_after_imputation_collision"] = ov.pop("test_rows_exactly_in_train")

    out = os.path.join(OUT_ROOT, name)
    os.makedirs(out, exist_ok=True)
    arrays = {"X_train": Xtr, "X_test": Xte, "y_train": ytr, "y_test": yte}
    if "_group" in train.columns:
        arrays.update(g_train=np.asarray(train["_group"].values, dtype=str),
                      g_test=np.asarray(test["_group"].values[~exact], dtype=str))
    # Pre-imputation encoded features (all candidate columns, NaN kept), row-aligned with X_*.
    # Lets experiments refit column selection, imputation and scaling on a subset (e.g. public data).
    raw_cols = [c for c in train.columns if c not in ("label", "_group")]
    assert_no_target_columns(name, raw_cols)
    arrays.update(Xraw_train=train[raw_cols].to_numpy(dtype=np.float64),
                  Xraw_test=test[raw_cols].to_numpy(dtype=np.float64)[~exact])
    with open(os.path.join(out, "raw_columns.json"), "w") as f:
        json.dump(raw_cols, f)
    for k, v in arrays.items():
        np.save(os.path.join(out, f"{k}.npy"), v)

    report = {"dataset": name, "dedup": dedup, "balance": bal, "rededup": rededup,
              "features": feats, "num_features": len(feats),
              "train": [int(len(Xtr)), int((ytr == 1).sum())],
              "test": [int(len(Xte)), int((yte == 1).sum())],
              "overlap_check": ov, "legacy": legacy_overlap(name)}
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, f"data_cleaning_{name}.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "features"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="all", choices=["botiot", "toniot", "edgeiiot", "all"])
    args = p.parse_args()
    for name in (CONFIGS if args.dataset == "all" else [args.dataset]):
        run(name)
