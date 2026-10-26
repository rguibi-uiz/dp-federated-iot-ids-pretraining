"""
Edge-IIoTset preprocessing -> processed_edgeiiot/{X_train,X_test,y_train,y_test}.npy

Mirrors prepare_botiot_full.py exactly (same cleaning, balancing, stratified
split, and StandardScaler-fit-on-train-only contract) so the downstream
federated / DP / MIA scripts treat Edge-IIoTset identically to Bot-IoT and
TON-IoT.

Source file:
    data/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv
    (the authors' pre-selected ML/DL CSV, 157,800 flows, 61 features +
     Attack_label (binary) + Attack_type (15-class)).

Leaky / identifier columns are removed using the drop list published by the
dataset authors (Ferrag et al., 2022). These carry raw IPs, timestamps,
ports, and literal attack payloads (SQLi / shellshock strings) that would
otherwise let a classifier memorize signatures instead of learning traffic
behaviour and would inflate the near-ceiling results the reviewers flagged.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = "data/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"
OUTPUT_DIR = "processed_edgeiiot"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Max collected per class before final balancing (mirrors prepare_botiot_full.py)
MAX_NORMAL = 50000
MAX_ATTACK = 50000

# Binary label column already present in the ML CSV (0 = Normal, 1 = attack).
LABEL_COL = "Attack_label"

# Canonical leaky / identifier drop list (Ferrag et al., Edge-IIoTset).
# These hold raw IPs, MACs, timestamps, ports and literal attack payloads.
DROP_COLS = [
    "frame.time",
    "ip.src_host",
    "ip.dst_host",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "http.file_data",
    "http.request.full_uri",
    "http.request.uri.query",
    "http.referer",
    "icmp.transmit_timestamp",
    "tcp.options",
    "tcp.payload",
    "tcp.srcport",
    "tcp.dstport",
    "udp.port",
    "mqtt.msg",
    # multi-class label: dropped for the binary task (kept out of features)
    "Attack_type",
]


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # 1) Binary label (Attack_label is already 0/1)
    df["label"] = (df[LABEL_COL] != 0).astype(int)

    # 2) Drop leaky / identifier columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # 3) Drop original label column
    if LABEL_COL in df.columns and LABEL_COL != "label":
        df = df.drop(columns=[LABEL_COL], errors="ignore")

    # 4) Normalize common missing markers
    df = df.replace(["-", " ", "", "NaN", "nan", "None", "none"], np.nan)

    # 5) Convert columns (numeric where possible, else ordinal category codes)
    for col in df.columns:
        if col == "label":
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > 0.5 * len(df[col]):
                df[col] = converted
            else:
                df[col] = df[col].astype("category").cat.codes
                df[col] = df[col].replace(-1, np.nan)

    # 6) Replace inf
    df = df.replace([np.inf, -np.inf], np.nan)

    # 7) Drop columns with > 50% missing
    missing_ratio = df.isna().mean()
    bad_cols = missing_ratio[missing_ratio > 0.5].index.tolist()
    if bad_cols:
        print("    Dropping high-missing columns:", bad_cols)
        df = df.drop(columns=bad_cols, errors="ignore")

    # 8) Fill remaining NaN (numeric -> median, else 0)
    for col in df.columns:
        if col == "label":
            continue
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(0)

    # 9) Drop constant columns (zero variance carries no signal)
    nunique = df.drop(columns=["label"]).nunique()
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        print("    Dropping constant columns:", const_cols)
        df = df.drop(columns=const_cols, errors="ignore")

    df = df.dropna(subset=["label"])
    return df


def main():
    ensure_dir(OUTPUT_DIR)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    print(f"Reading {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    print("  raw shape:", df.shape)

    if LABEL_COL not in df.columns:
        raise ValueError(f"No '{LABEL_COL}' column")

    df = preprocess(df)
    print("  cleaned shape:", df.shape)
    print("  label counts:", df["label"].value_counts().to_dict())

    normal_df = df[df["label"] == 0]
    attack_df = df[df["label"] == 1]

    # Collect up to the per-class caps (deterministic sampling)
    normal_data = normal_df.sample(
        n=min(MAX_NORMAL, len(normal_df)), random_state=RANDOM_STATE
    )
    attack_data = attack_df.sample(
        n=min(MAX_ATTACK, len(attack_df)), random_state=RANDOM_STATE
    )

    print("\nBefore balancing:")
    print("  Normal:", len(normal_data))
    print("  Attack:", len(attack_data))

    # Final balancing to the minority class
    n_final = min(len(normal_data), len(attack_data))
    normal_data = normal_data.sample(n=n_final, random_state=RANDOM_STATE)
    attack_data = attack_data.sample(n=n_final, random_state=RANDOM_STATE)

    data = pd.concat([normal_data, attack_data], ignore_index=True)
    data = data.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    print("\n===== FINAL BALANCED DATASET =====")
    print("Shape:", data.shape)
    print(data["label"].value_counts())

    X = data.drop(columns=["label"]).values.astype(np.float32)
    y = data["label"].values.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
    data.to_csv(os.path.join(OUTPUT_DIR, "edgeiiot_balanced.csv"), index=False)

    metadata = {
        "num_samples": int(len(data)),
        "num_features": int(X.shape[1]),
        "feature_names": list(data.drop(columns=["label"]).columns),
        "normal_count": int((y == 0).sum()),
        "attack_count": int((y == 1).sum()),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "dropped_columns": DROP_COLS,
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved processed dataset in:", OUTPUT_DIR)
    print("num_features:", X.shape[1])
    print("Done.")


if __name__ == "__main__":
    main()
