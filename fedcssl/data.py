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


def split_indices(y, seed, num_clients=10, alpha=0.5, label_frac=0.2):
    """(labeled, unlabeled) row indices of each client: Dirichlet partition, then a per-client split."""
    rng = np.random.default_rng(seed)
    parts = []
    for idx in dirichlet_partition(y, num_clients, alpha, rng):
        idx = rng.permutation(idx)
        n_l = max(1, int(round(label_frac * len(idx))))
        parts.append((idx[:n_l], idx[n_l:]))
    return parts


def build_clients(dataset, seed, num_clients=10, alpha=0.5, label_frac=0.2, preprocess="unlabeled"):
    """Each client k gets a labeled pool D_k^l and a DISJOINT unlabeled pool D_k^u.

    preprocess="unlabeled" (correction v2, default): column selection, median imputation and standardization are
        fitted on the union of the clients' unlabeled pools only, so no labeled (DP-protected) record influences
        the features; the guarantee for D_k^l is then conditional on the unlabeled pools, as stated in the paper.
    preprocess="trainsplit": the data_clean/ features, whose transform was fitted on the whole training split,
        labeled records included. Reproduces the runs made before correction v2 (archive/ssl_trainsplit_preproc/).
    The partition and the labeled/unlabeled split are identical in both modes for a given seed.
    """
    X, y, X_test, y_test = load_split(dataset)
    parts = split_indices(y, seed, num_clients, alpha, label_frac)
    if preprocess == "unlabeled":
        from fedcssl.public import fit_public_preprocessing
        unl_all = np.concatenate([u for _, u in parts])
        if len(unl_all) == 0:
            raise ValueError("preprocess='unlabeled' needs a non-empty unlabeled pool")
        Xraw = np.load(os.path.join(DATA_ROOT, dataset, "Xraw_train.npy"))
        z, _ = fit_public_preprocessing(Xraw[unl_all])
        X, X_test = z(Xraw), z(np.load(os.path.join(DATA_ROOT, dataset, "Xraw_test.npy")))
    elif preprocess != "trainsplit":
        raise ValueError(preprocess)
    clients = [{"X_l": X[lab], "y_l": y[lab], "X_u": X[unl], "m": int(len(lab))}  # m: public size
               for lab, unl in parts]
    return clients, (X, y), (X_test, y_test)
