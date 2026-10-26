import os
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


INPUT_FILE = "data/toniots/train_test_network.csv"
OUTPUT_DIR = "processed_toniot"

RANDOM_STATE = 42
TEST_SIZE = 0.2

MAX_NORMAL = 200000
MAX_ATTACK = 200000


DROP_COLS = [
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "ts",
    "flow_id"
]


LABEL_CANDIDATES = ["label", "type", "attack"]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def detect_label_column(df):

    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c

    raise ValueError("No label column detected")


def preprocess(df):

    label_col = detect_label_column(df)
    print("Detected label column:", label_col)

    # Create binary label
    if df[label_col].dtype == object:
        df["label"] = df[label_col].apply(
            lambda x: 0 if str(x).lower() == "normal" else 1
        )
    else:
        df["label"] = (df[label_col] != 0).astype(int)

    # Drop original column only if different
    if label_col != "label":
        df = df.drop(columns=[label_col], errors="ignore")

    # Drop useless columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # Replace weird values
    df = df.replace(["-", "", " ", "nan", "NaN"], np.nan)

    # Encode categorical columns
    for col in df.columns:

        if col == "label":
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category").cat.codes

    # Replace inf
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Fill missing values
    for col in df.columns:

        if col == "label":
            continue

        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=["label"])

    return df

def main():

    ensure_dir(OUTPUT_DIR)

    print("Loading dataset...")
    df = pd.read_csv(INPUT_FILE, low_memory=False)

    print("Original shape:", df.shape)

    df = preprocess(df)

    print("Cleaned shape:", df.shape)

    # Split normal / attack
    normal = df[df["label"] == 0]
    attack = df[df["label"] == 1]

    print("Original distribution:")
    print(df["label"].value_counts())

    # First cap each class if needed
    normal = normal.sample(min(MAX_NORMAL, len(normal)), random_state=RANDOM_STATE)
    attack = attack.sample(min(MAX_ATTACK, len(attack)), random_state=RANDOM_STATE)

    # Then enforce final balancing
    n_final = min(len(normal), len(attack))

    normal = normal.sample(n=n_final, random_state=RANDOM_STATE)
    attack = attack.sample(n=n_final, random_state=RANDOM_STATE)

    data = pd.concat([normal, attack], ignore_index=True)
    data = data.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print("\nBalanced dataset:")
    print(data["label"].value_counts())

    X = data.drop(columns=["label"]).values.astype(np.float32)
    y = data["label"].values.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    np.save(f"{OUTPUT_DIR}/X_train.npy", X_train)
    np.save(f"{OUTPUT_DIR}/X_test.npy", X_test)
    np.save(f"{OUTPUT_DIR}/y_train.npy", y_train)
    np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)

    data.to_csv(f"{OUTPUT_DIR}/toniots_balanced.csv", index=False)

    metadata = {
        "num_samples": int(len(data)),
        "num_features": int(X.shape[1]),
        "normal_count": int((y == 0).sum()),
        "attack_count": int((y == 1).sum()),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
    }

    with open(f"{OUTPUT_DIR}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved processed dataset to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()