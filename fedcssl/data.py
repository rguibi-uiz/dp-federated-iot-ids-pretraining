"""Federated data: per-seed Dirichlet partition and disjoint labeled / unlabeled pools."""

import os

import numpy as np

DATA_ROOT = "data_clean"


def load_split(dataset):
    d = os.path.join(DATA_ROOT, dataset)
    return tuple(np.load(os.path.join(d, f"{k}.npy")) for k in ("X_train", "y_train", "X_test", "y_test"))


def dirichlet_partition(y, num_clients, alpha, rng, min_size=200, max_trials=1000):
    classes = np.unique(y)
    for _ in range(max_trials):
        parts = [[] for _ in range(num_clients)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            cuts = (np.cumsum(rng.dirichlet(np.full(num_clients, alpha))) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p, dtype=np.int64) for p in parts]
    raise ValueError("no Dirichlet partition satisfies min_size")


def build_clients(dataset, seed, num_clients=10, alpha=0.5, label_frac=0.2):
    """Each client k gets a labeled pool D_k^l and a DISJOINT unlabeled pool D_k^u.

    label_frac = 1.0 gives fully labeled clients with an empty unlabeled pool.
    """
    X, y, X_test, y_test = load_split(dataset)
    rng = np.random.default_rng(seed)
    clients = []
    for idx in dirichlet_partition(y, num_clients, alpha, rng):
        idx = rng.permutation(idx)
        n_l = max(1, int(round(label_frac * len(idx))))
        lab, unl = idx[:n_l], idx[n_l:]
        clients.append({"X_l": X[lab], "y_l": y[lab], "X_u": X[unl], "m": int(len(lab))})  # m: public size
    return clients, (X, y), (X_test, y_test)
