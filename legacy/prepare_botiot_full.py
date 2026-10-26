import os
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = "data/bot_iot_full/*.csv"
OUTPUT_DIR = "processed_botiot"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Taille max à collecter avant équilibrage
MAX_NORMAL = 50000
MAX_ATTACK = 50000

DROP_COLS = [
    "pkSeqID",
    "stime",
    "ltime",
    "saddr",
    "daddr",
    "sport",
    "dport",
    "category",
    "subcategory",
]

LABEL_COL = "attack"


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def preprocess_one_file(df: pd.DataFrame) -> pd.DataFrame:
    # 1) Binary label
    df["label"] = (df[LABEL_COL] != 0).astype(int)

    # 2) Drop unused columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # 3) Drop original label column
    if LABEL_COL in df.columns and LABEL_COL != "label":
        df = df.drop(columns=[LABEL_COL], errors="ignore")

    # 4) Normalize common missing markers
    df = df.replace(["-", " ", "", "NaN", "nan", "None", "none"], np.nan)

    # 5) Convert columns
    for col in df.columns:
        if col == "label":
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")

            # If numeric conversion mostly works, keep numeric
            if converted.notna().sum() > 0.5 * len(df[col]):
                df[col] = converted
            else:
                # Otherwise categorical encoding
                df[col] = df[col].astype("category").cat.codes
                df[col] = df[col].replace(-1, np.nan)

    # 6) Replace inf
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # 7) Drop columns with too many missing values
    missing_ratio = df.isna().mean()
    bad_cols = missing_ratio[missing_ratio > 0.5].index.tolist()
    if bad_cols:
        print("    Dropping high-missing columns:", bad_cols)
        df = df.drop(columns=bad_cols, errors="ignore")

    # 8) Fill remaining numeric NaN with median
    for col in df.columns:
        if col == "label":
            continue
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
            else:
                df[col] = df[col].fillna(0)

    # 9) Final safety
    df = df.dropna(subset=["label"])

    return df


def main():
    ensure_dir(OUTPUT_DIR)

    files = sorted(glob.glob(DATA_PATH))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {DATA_PATH}")

    normal_parts = []
    attack_parts = []

    normal_count = 0
    attack_count = 0

    print(f"Found {len(files)} files")

    for f in files:
        print(f"\nProcessing: {f}")

        try:
            df = pd.read_csv(f, low_memory=False)
        except Exception as e:
            print(f"  Failed to read {f}: {e}")
            continue

        print("  raw shape:", df.shape)

        if LABEL_COL not in df.columns:
            print(f"  skipped: no '{LABEL_COL}' column")
            continue

        df = preprocess_one_file(df)
        print("  cleaned shape:", df.shape)

        if df.empty:
            print("  skipped: empty after preprocessing")
            continue

        label_counts = df["label"].value_counts(dropna=False).to_dict()
        print("  label counts:", label_counts)

        normal_df = df[df["label"] == 0]
        attack_df = df[df["label"] == 1]

        # Collect normal samples
        if normal_count < MAX_NORMAL and len(normal_df) > 0:
            need_n = MAX_NORMAL - normal_count
            take_n = min(need_n, len(normal_df))
            sampled_n = normal_df.sample(n=take_n, random_state=RANDOM_STATE)
            normal_parts.append(sampled_n)
            normal_count += take_n

        # Collect attack samples
        if attack_count < MAX_ATTACK and len(attack_df) > 0:
            need_a = MAX_ATTACK - attack_count
            take_a = min(need_a, len(attack_df))
            sampled_a = attack_df.sample(n=take_a, random_state=RANDOM_STATE)
            attack_parts.append(sampled_a)
            attack_count += take_a

        print(f"  collected normal={normal_count}, attack={attack_count}")

        # Stop early if enough for both
        if normal_count >= MAX_NORMAL and attack_count >= MAX_ATTACK:
            print("Target collection reached. Stopping early.")
            break

        del df, normal_df, attack_df

    if normal_count == 0 or attack_count == 0:
        raise ValueError(
            f"Could not build dataset. normal={normal_count}, attack={attack_count}"
        )

    normal_data = pd.concat(normal_parts, ignore_index=True)
    attack_data = pd.concat(attack_parts, ignore_index=True)

    print("\nBefore balancing:")
    print("  Normal:", len(normal_data))
    print("  Attack:", len(attack_data))

    # IMPORTANT: final balancing
    n_final = min(len(normal_data), len(attack_data))

    normal_data = normal_data.sample(n=n_final, random_state=RANDOM_STATE)
    attack_data = attack_data.sample(n=n_final, random_state=RANDOM_STATE)

    data = pd.concat([normal_data, attack_data], ignore_index=True)
    data = data.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    print("\n===== FINAL BALANCED DATASET =====")
    print("Shape:", data.shape)
    print(data["label"].value_counts())
    print(data["label"].value_counts(normalize=True))

    X = data.drop(columns=["label"]).values.astype(np.float32)
    y = data["label"].values.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)

    data.to_csv(os.path.join(OUTPUT_DIR, "botiot_balanced.csv"), index=False)

    metadata = {
        "num_samples": int(len(data)),
        "num_features": int(X.shape[1]),
        "normal_count": int((y == 0).sum()),
        "attack_count": int((y == 1).sum()),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved processed dataset in:", OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()