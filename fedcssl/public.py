"""Public / private split and centralized pretraining on the public pool."""

import os

import numpy as np
import torch
import torch.nn as nn

from fedcssl.data import DATA_ROOT, dirichlet_partition, load_split
from fedcssl.train import HP, make_loader, nt_xent, set_seed
from src.model import FedCSSLModel


def srcip_public(groups, y, rng, target=0.2, band=(0.1, 0.3), tries=5000):
    """Indices of a public pool made of whole source IPs: the pool is closest to `target` of
    the rows, and holds between band[0] and band[1] of each class.

    Works on per-IP class counts; the shares are the same integer ratios as computing them over
    rows, so the selected pool is identical to the row-wise search (tests/test_machine_disjointness.py)."""
    ips, inv = np.unique(groups, return_inverse=True)
    counts = np.stack([np.bincount(inv[y == c], minlength=len(ips)) for c in (0, 1)])
    totals = counts.sum(1)
    best, best_gap = None, np.inf
    for _ in range(tries):
        chosen = rng.choice(ips, rng.integers(1, len(ips)), replace=False)
        sel = np.isin(ips, chosen)
        picked = counts[:, sel].sum(1)
        shares = picked / totals
        if not all(band[0] <= s <= band[1] for s in shares):
            continue
        gap = abs(picked.sum() / len(y) - target)
        if gap < best_gap:
            best, best_gap = sel, gap
    if best is None:
        raise ValueError("no source-IP subset satisfies the class-share band")
    mask = best[inv]
    return np.where(mask)[0], np.where(~mask)[0]


def fit_public_preprocessing(Xraw_pub):
    """Column selection, median imputation and standardization fitted on public rows only.

    Same rules as data_prep/prepare_clean.py (drop columns > 50% missing or constant), but the
    statistics come from the public pool, so no private record influences the transform."""
    missing = np.isnan(Xraw_pub).mean(0)
    medians = np.nanmedian(np.where(np.isnan(Xraw_pub).all(0), 0.0, Xraw_pub), axis=0)
    filled = np.where(np.isnan(Xraw_pub), medians, Xraw_pub)
    keep = (missing <= 0.5) & (np.ptp(filled, axis=0) > 0)
    mean, std = filled[:, keep].mean(0), filled[:, keep].std(0)

    def transform(Xraw):
        Xf = np.where(np.isnan(Xraw), medians, Xraw)[:, keep]
        return ((Xf - mean) / std).astype(np.float32)

    return transform, keep


def split_public_private(dataset, y, rng, public_frac, mode):
    """Indices of the public pool and of the private rows. Consumes `rng` (the client partition
    draws from the same generator afterwards)."""
    if mode == "srcip":
        groups = np.load(os.path.join(DATA_ROOT, dataset, "g_train.npy"))
        return srcip_public(groups, y, rng, target=public_frac)
    perm = rng.permutation(len(y))
    n_pub = int(round(public_frac * len(y)))
    return perm[:n_pub], perm[n_pub:]


def build_public_private(dataset, seed, public_frac=0.2, num_clients=10, alpha=0.5, mode="random",
                         preprocess="legacy"):
    """Public pool + Dirichlet-partitioned private clients (all labeled).

    mode="random": a random public_frac of the training rows.
    mode="srcip":  whole source IPs (TON-IoT only), so public and private traffic come from
                   different machines; public_frac is the target size.

    preprocess="legacy": the data_clean/ features (column selection and imputation fitted on the
        full training split, i.e. also on private rows), re-standardized with public statistics.
        This is what the experiments in outputs_public*/ used.
    preprocess="public": column selection, imputation and standardization all fitted on the
        public pool only (fit_public_preprocessing). Required for an end-to-end guarantee.

    The random draws (public pool, then client partition) are identical in both modes, so for a
    given seed both modes use the same public rows and the same clients."""
    X, y, X_test, y_test = load_split(dataset)
    rng = np.random.default_rng(seed)
    pub, priv = split_public_private(dataset, y, rng, public_frac, mode)
    if preprocess == "public":
        Xraw = np.load(os.path.join(DATA_ROOT, dataset, "Xraw_train.npy"))
        Xraw_test = np.load(os.path.join(DATA_ROOT, dataset, "Xraw_test.npy"))
        z, _ = fit_public_preprocessing(Xraw[pub])
        X, X_test = Xraw, Xraw_test
    elif preprocess == "legacy":
        mean, std = X[pub].mean(0), X[pub].std(0)
        std[std == 0] = 1.0
        z = lambda a: ((a - mean) / std).astype(np.float32)
    else:
        raise ValueError(preprocess)
    Xp, yp = z(X[priv]), y[priv]
    clients = [{"X_l": Xp[idx], "y_l": yp[idx], "X_u": Xp[:0], "m": int(len(idx))}  # m: public size
               for idx in dirichlet_partition(yp, num_clients, alpha, rng)]
    return clients, (z(X[pub]), y[pub]), (z(X_test), y_test)


def pretrain_public(public, kind, seed, epochs=20):
    """kind='cssl': NT-Xent on public features (no labels); classifier left at random init.
    kind='sup': supervised encoder + classifier on public labels."""
    set_seed(seed)
    X, y = public
    model = FedCSSLModel(X.shape[1], HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
    model.train()
    if kind == "cssl":
        opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.projection.parameters()),
                               lr=HP["lr"], weight_decay=HP["weight_decay"])
        for _ in range(epochs):
            for (xb,) in make_loader(X, drop_last=True):
                x1 = xb + HP["aug_noise_std"] * torch.randn_like(xb)
                x2 = xb * (torch.rand_like(xb) >= HP["aug_mask_prob"]).float()
                loss = nt_xent(model.projection(model.encoder(x1)), model.projection(model.encoder(x2)),
                               HP["temperature"])
                opt.zero_grad()
                loss.backward()
                opt.step()
    elif kind == "sup":
        opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.classifier.parameters()),
                               lr=HP["lr"], weight_decay=HP["weight_decay"])
        criterion = nn.CrossEntropyLoss()
        for _ in range(epochs):
            for xb, yb in make_loader(X, y):
                loss = criterion(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
    else:
        raise ValueError(kind)
    return model.state_dict()
