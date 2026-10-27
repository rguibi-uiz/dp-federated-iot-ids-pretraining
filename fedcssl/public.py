"""Public / private split and centralized pretraining on the public pool."""

import numpy as np
import torch
import torch.nn as nn

from fedcssl.data import dirichlet_partition, load_split
from fedcssl.train import HP, make_loader, nt_xent, set_seed
from src.model import FedCSSLModel


def build_public_private(dataset, seed, public_frac=0.2, num_clients=10, alpha=0.5):
    """Random public pool + Dirichlet-partitioned private clients (all labeled).

    Features are re-standardized with public-pool statistics. data_clean/ arrays are an
    affine transform of the raw features, so this equals standardizing the raw data with
    public statistics only."""
    X, y, X_test, y_test = load_split(dataset)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_pub = int(round(public_frac * len(y)))
    pub, priv = perm[:n_pub], perm[n_pub:]
    mean, std = X[pub].mean(0), X[pub].std(0)
    std[std == 0] = 1.0
    z = lambda a: ((a - mean) / std).astype(np.float32)
    Xp, yp = z(X[priv]), y[priv]
    clients = [{"X_l": Xp[idx], "y_l": yp[idx], "X_u": Xp[:0]}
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
