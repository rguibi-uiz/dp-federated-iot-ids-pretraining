"""
Post-drift federated partition for TON-IoT.

Same drift design as Bot-IoT: switches from alpha=0.5 (pre-drift) to
alpha=0.1 (post-drift) with a different random seed.

Pre-drift partition  : federated_data_toniot/          (alpha=0.5, seed=42)
Post-drift partition : federated_data_toniot_postdrift/ (alpha=0.1, seed=100)
"""

import os
import json
import random
import numpy as np
from pathlib import Path


# =========================
# CONFIGURATION
# =========================
DATA_DIR = "processed_toniot"
OUTPUT_DIR = "federated_data_toniot_postdrift"

NUM_CLIENTS = 10
ALPHA = 0.1
SEED = 100
MIN_SAMPLES_PER_CLIENT = 200


# =========================
# UTILS
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_data():
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    print("Loaded TON-IoT training data:")
    print("  X_train:", X_train.shape)
    print("  y_train:", y_train.shape)
    return X_train, y_train


def dirichlet_partition(y, num_clients, alpha, min_samples_per_client=200,
                        max_trials=200, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)
    class_indices = {c: np.where(y == c)[0] for c in classes}

    for trial in range(max_trials):
        client_indices = [[] for _ in range(num_clients)]
        for c in classes:
            idx_c = class_indices[c].copy()
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(alpha=np.ones(num_clients) * alpha)
            split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            splits = np.split(idx_c, split_points)
            for client_id in range(num_clients):
                client_indices[client_id].extend(splits[client_id].tolist())

        sizes = [len(idx) for idx in client_indices]
        if min(sizes) >= min_samples_per_client:
            print(f"TON-IoT post-drift partition OK after {trial+1} trial(s).")
            return [np.array(idx, dtype=np.int64) for idx in client_indices]

    raise ValueError(
        f"Could not create TON-IoT post-drift partition after {max_trials} trials."
    )


def summarize_clients(y, client_indices):
    stats = {}
    print("\n===== TON-IoT POST-DRIFT CLIENT DISTRIBUTIONS =====")
    for client_id, idx in enumerate(client_indices):
        y_client = y[idx]
        unique, counts = np.unique(y_client, return_counts=True)
        dist = {int(k): int(v) for k, v in zip(unique, counts)}
        stats[f"client_{client_id}"] = {
            "num_samples": int(len(idx)),
            "label_distribution": dist,
        }
        pct_attack = dist.get(1, 0) / len(idx) * 100
        print(f"  Client {client_id}: {len(idx)} samples | attack={pct_attack:.1f}%")
    return stats


def save_clients(X, y, client_indices, output_dir):
    ensure_dir(output_dir)
    for client_id, idx in enumerate(client_indices):
        np.save(os.path.join(output_dir, f"X_client_{client_id}.npy"), X[idx])
        np.save(os.path.join(output_dir, f"y_client_{client_id}.npy"), y[idx])


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)
    ensure_dir(OUTPUT_DIR)

    X_train, y_train = load_data()

    client_indices = dirichlet_partition(
        y=y_train,
        num_clients=NUM_CLIENTS,
        alpha=ALPHA,
        min_samples_per_client=MIN_SAMPLES_PER_CLIENT,
        seed=SEED,
    )

    save_clients(X_train, y_train, client_indices, OUTPUT_DIR)
    stats = summarize_clients(y_train, client_indices)

    metadata = {
        "num_clients": NUM_CLIENTS,
        "alpha": ALPHA,
        "seed": SEED,
        "drift_description": (
            "Post-drift TON-IoT partition: alpha=0.1 vs pre-drift alpha=0.5."
        ),
        "min_samples_per_client": MIN_SAMPLES_PER_CLIENT,
        "total_train_samples": int(len(y_train)),
        "clients": stats,
    }

    with open(os.path.join(OUTPUT_DIR, "client_stats.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTON-IoT post-drift datasets saved in: {OUTPUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
