import os
import json
import random
import numpy as np
from pathlib import Path


# =========================
# CONFIGURATION
# =========================
DATA_DIR = "processed_edgeiiot"
OUTPUT_DIR = "federated_data_edgeiiot"

NUM_CLIENTS = 10
ALPHA = 0.5              # 1.0 = near IID, 0.5 = moderate Non-IID, 0.1 = strong Non-IID
SEED = 42
MIN_SAMPLES_PER_CLIENT = 50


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

    print("Loaded training data:")
    print("  X_train:", X_train.shape)
    print("  y_train:", y_train.shape)

    return X_train, y_train


def dirichlet_partition(y, num_clients, alpha, min_samples_per_client=10, max_trials=100, seed=42):
    """
    Partition labels y into num_clients according to Dirichlet distribution.
    Returns a list of index arrays, one per client.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)

    class_indices = {c: np.where(y == c)[0] for c in classes}

    for trial in range(max_trials):
        client_indices = [[] for _ in range(num_clients)]

        for c in classes:
            idx_c = class_indices[c].copy()
            rng.shuffle(idx_c)

            # Sample proportions from Dirichlet
            proportions = rng.dirichlet(alpha=np.ones(num_clients) * alpha)

            # Convert proportions to split points
            split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            splits = np.split(idx_c, split_points)

            for client_id in range(num_clients):
                client_indices[client_id].extend(splits[client_id].tolist())

        # Check min samples per client
        sizes = [len(idx) for idx in client_indices]
        if min(sizes) >= min_samples_per_client:
            print(f"Dirichlet partition successful after {trial+1} trial(s).")
            return [np.array(idx, dtype=np.int64) for idx in client_indices]

    raise ValueError(
        f"Could not create a valid Dirichlet partition after {max_trials} trials. "
        f"Try increasing alpha or reducing min_samples_per_client."
    )


def summarize_clients(y, client_indices):
    stats = {}

    print("\n===== CLIENT DISTRIBUTIONS =====")
    for client_id, idx in enumerate(client_indices):
        y_client = y[idx]
        unique, counts = np.unique(y_client, return_counts=True)
        dist = {int(k): int(v) for k, v in zip(unique, counts)}

        stats[f"client_{client_id}"] = {
            "num_samples": int(len(idx)),
            "label_distribution": dist
        }

        print(f"Client {client_id}: {len(idx)} samples | distribution = {dist}")

    return stats


def save_clients(X, y, client_indices, output_dir):
    ensure_dir(output_dir)

    for client_id, idx in enumerate(client_indices):
        X_client = X[idx]
        y_client = y[idx]

        np.save(os.path.join(output_dir, f"X_client_{client_id}.npy"), X_client)
        np.save(os.path.join(output_dir, f"y_client_{client_id}.npy"), y_client)


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)
    ensure_dir(OUTPUT_DIR)

    X_train, y_train = load_data()

    # Partition
    client_indices = dirichlet_partition(
        y=y_train,
        num_clients=NUM_CLIENTS,
        alpha=ALPHA,
        min_samples_per_client=MIN_SAMPLES_PER_CLIENT,
        seed=SEED
    )

    # Save client data
    save_clients(X_train, y_train, client_indices, OUTPUT_DIR)

    # Summarize
    stats = summarize_clients(y_train, client_indices)

    metadata = {
        "num_clients": NUM_CLIENTS,
        "alpha": ALPHA,
        "seed": SEED,
        "min_samples_per_client": MIN_SAMPLES_PER_CLIENT,
        "total_train_samples": int(len(y_train)),
        "clients": stats
    }

    with open(os.path.join(OUTPUT_DIR, "client_stats.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nClient datasets saved in: {OUTPUT_DIR}")
    print(f"Statistics saved to: {os.path.join(OUTPUT_DIR, 'client_stats.json')}")
    print("Done.")


if __name__ == "__main__":
    main()