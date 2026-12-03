"""Local training procedures and the federated loop.

Methods:
  fedavg, fedavg_dp          supervised on D_k^l
  fedprox, fedprox_dp        + proximal pull mu*(w - w_global) added to the (noisy) gradient
                             before every optimizer step
  fed_cssl, fed_cssl_dp      NT-Xent pretraining on D_k^u (no DP), then supervised on D_k^l

DP-SGD covers the supervised step only. Because D_k^u and D_k^l are disjoint, the
(eps, delta) guarantee for labeled records is conditional on the fixed unlabeled pools.
"""

import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from opacus import PrivacyEngine
from opacus.data_loader import DPDataLoader
from opacus.accountants import PRVAccountant, RDPAccountant
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, TensorDataset

from src.model import FedCSSLModel

HP = {
    "rounds": 30, "client_fraction": 0.6, "batch_size": 64, "local_epochs": 1,
    "lr": 1e-3, "weight_decay": 1e-5, "temperature": 0.2, "aug_noise_std": 0.05,
    "aug_mask_prob": 0.1, "max_grad_norm": 1.0, "delta": 1e-5,
    "hidden_dim": 128, "latent_dim": 64, "proj_dim": 32,
    # False (default): historical behaviour used for every reported experiment -- the Poisson sampler runs
    # int(1/q) batches per epoch (Opacus), one fewer than ceil(m/B) when 1/q evaluates just below an integer.
    # True: exactly ceil(m/B) batches per epoch, computed with integer arithmetic. Reproduces the paper only
    # when False.
    "exact_steps": False,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(X, y=None, shuffle=True, drop_last=False):
    tensors = [torch.from_numpy(X).float()]
    if y is not None:
        tensors.append(torch.from_numpy(y).long())
    return DataLoader(TensorDataset(*tensors), batch_size=HP["batch_size"], shuffle=shuffle,
                      drop_last=drop_last)


def supervised_params(model):
    return list(model.encoder.parameters()) + list(model.classifier.parameters())


@torch.no_grad()
def evaluate(model, X, y, return_scores=False):
    """Test metrics at the fixed decision rule argmax (= threshold 0.5), chosen without test data.
    pr_auc: average precision; tpr_at_fpr1: highest TPR with FPR <= 1% (threshold-free summary)."""
    model.eval()
    logits = torch.cat([model(xb) for (xb,) in make_loader(X, shuffle=False)])
    prob = torch.softmax(logits, 1)[:, 1].numpy()
    pred = logits.argmax(1).numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"accuracy": float((pred == y).mean()), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "auc": float(roc_auc_score(y, prob)), "fpr": float(fp / max(fp + tn, 1)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    fpr_c, tpr_c, _ = roc_curve(y, prob)
    out.update(pr_auc=float(average_precision_score(y, prob)), tpr_at_fpr1=float(tpr_c[fpr_c <= 0.01].max()))
    if return_scores:
        out["_scores"] = prob.astype(np.float32)
        out["_pred"] = pred.astype(np.int8)   # the exact decisions behind tp/fp/tn/fn (argmax; a 0.5 tie -> benign)
    return out


def nt_xent(v1, v2, tau):
    labels = torch.arange(v1.size(0))
    return (F.cross_entropy(v1 @ v2.T / tau, labels) + F.cross_entropy(v2 @ v1.T / tau, labels)) / 2


class FedMFRModel(FedCSSLModel):
    """FedCSSLModel plus a linear decoder for masked-feature reconstruction. The decoder is created
    after the base layers, so the base initialization is identical to FedCSSLModel for a seed."""

    def __init__(self, input_dim, *args):
        super().__init__(input_dim, *args)
        self.decoder = nn.Linear(HP["latent_dim"], input_dim)


def mfr_pretrain(model, X_u):
    """Masked-feature reconstruction (denoising autoencoder, VIME family): zero 10% of the features,
    reconstruct the clean input from the encoder output (MSE). Per-sample loss, no negatives."""
    if len(X_u) < 2:
        return
    model.train()
    opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.decoder.parameters()),
                           lr=HP["lr"], weight_decay=HP["weight_decay"])
    for _ in range(HP["local_epochs"]):
        for (xb,) in make_loader(X_u, drop_last=len(X_u) > HP["batch_size"]):
            x_in = xb * (torch.rand_like(xb) >= HP["aug_mask_prob"]).float()
            loss = F.mse_loss(model.decoder(model.encoder(x_in)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def cssl_pretrain(model, X_u):
    if len(X_u) < 2:
        return
    model.train()
    opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.projection.parameters()),
                           lr=HP["lr"], weight_decay=HP["weight_decay"])
    for _ in range(HP["local_epochs"]):
        for (xb,) in make_loader(X_u, drop_last=len(X_u) > HP["batch_size"]):
            x1 = xb + HP["aug_noise_std"] * torch.randn_like(xb)
            x2 = xb * (torch.rand_like(xb) >= HP["aug_mask_prob"]).float()
            v1 = model.projection(model.encoder(x1))
            v2 = model.projection(model.encoder(x2))
            loss = nt_xent(v1, v2, HP["temperature"])
            opt.zero_grad()
            loss.backward()
            opt.step()


def scarf_pretrain(model, X_u, corruption=0.6, tau=1.0):
    """SCARF (Bahri et al., ICLR 2022): InfoNCE between a record and a corrupted copy in which a random
    `corruption` share of the features is replaced by the same feature of a random record of the client's own
    unlabeled pool (its empirical marginal). Defaults are SCARF's (corruption 0.6, temperature 1.0)."""
    if len(X_u) < 2:
        return
    model.train()
    pool = torch.from_numpy(X_u).float()
    cols = torch.arange(pool.shape[1])
    opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.projection.parameters()),
                           lr=HP["lr"], weight_decay=HP["weight_decay"])
    for _ in range(HP["local_epochs"]):
        for (xb,) in make_loader(X_u, drop_last=len(X_u) > HP["batch_size"]):
            donors = pool[torch.randint(len(pool), xb.shape), cols]
            x2 = torch.where(torch.rand_like(xb) < corruption, donors, xb)
            loss = nt_xent(model.projection(model.encoder(xb)), model.projection(model.encoder(x2)), tau)
            opt.zero_grad()
            loss.backward()
            opt.step()


def public_size(client):
    """Declared client size m_k: public metadata fixed by the benchmark protocol (equal to the client's
    labeled-set size in the benchmark). Every DP parameter and the aggregation weight depend on m_k only,
    never on the size of the data actually held, so neighbouring datasets run the same mechanism."""
    return client.get("m", len(client["y_l"]))


def batches_per_epoch(m):
    """Intended number of local steps per epoch for public size m: ceil(m/B), in integer arithmetic."""
    return (int(m) + HP["batch_size"] - 1) // HP["batch_size"]


def sampling_rate(m):
    return 1.0 / batches_per_epoch(m)


def supervised(model, X, y, mu=0.0, global_params=None, dp=None, accountants=(), public_size=None):
    """One local supervised pass. With dp={"sigma": ...} the update is DP-SGD: Poisson sampling with rate
    q = 1/ceil(m/B), ceil(m/B) steps per epoch, per-sample clipping, Gaussian noise, and division by the
    expected batch size int(m/len(loader)), where m = public_size (default len(y)). An empty Poisson batch still runs
    the clip-and-noise step (zero per-sample gradients plus noise), so the executed mechanism is the
    Poisson-subsampled Gaussian mechanism in every step. Every noisy step is recorded in each persistent
    per-client accountant. Returns the number of optimizer steps taken."""
    model.train()
    opt = torch.optim.Adam(supervised_params(model), lr=HP["lr"], weight_decay=HP["weight_decay"])
    loader = make_loader(X, y)
    module = model
    if dp is not None:
        m = len(y) if public_size is None else public_size
        q = sampling_rate(m)
        module, opt, _ = PrivacyEngine().make_private(
            module=model, optimizer=opt, data_loader=loader, poisson_sampling=False,
            noise_multiplier=dp["sigma"], max_grad_norm=HP["max_grad_norm"])
        # Sampling rate, steps (= ceil(m/B)) and gradient scaling from the public size m, not from len(y).
        loader = DPDataLoader(loader.dataset, sample_rate=q, collate_fn=loader.collate_fn)
        if HP["exact_steps"]:   # fix the batch count to ceil(m/B) instead of Opacus' int(1/q)
            loader.batch_sampler.steps = batches_per_epoch(m)
        # Gradient scaling as in Opacus' make_private, with m in place of len(y): m / (batches per epoch), where the
        # loader runs int(1/q) batches (one fewer than ceil(m/B) when 1/q rounds down in floating point).
        opt.expected_batch_size = int(m * (1 / len(loader)))
    base_opt = opt.original_optimizer if dp is not None else opt
    params = base_opt.param_groups[0]["params"]
    criterion = nn.CrossEntropyLoss()
    steps = 0
    for _ in range(HP["local_epochs"]):
        for xb, yb in loader:
            opt.zero_grad()
            out = module(xb)
            # Empty Poisson batch: out.sum() == 0 gives zero per-sample gradients, so pre_step adds noise only.
            (criterion(out, yb) if len(xb) else out.sum()).backward()
            if dp is not None and not opt.pre_step():  # clip + noise into p.grad
                continue
            if mu > 0:  # data-independent given current weights: post-processing
                for p, g in zip(params, global_params):
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    p.grad.add_(mu * (p.data - g))
            base_opt.step()
            steps += 1
            if dp is not None:
                for acc in accountants:
                    acc.step(noise_multiplier=dp["sigma"], sample_rate=loader.sample_rate)
    if dp is not None:
        module._close()
    return steps


def average(states, sizes):
    total = float(sum(sizes))
    return {k: sum(s[k] * (n / total) for s, n in zip(states, sizes)) for k in states[0]}


def calibrate_sigma(clients, schedule, target_eps):
    """Smallest sigma whose worst-case client epsilon (RDP) is <= target_eps.

    Uses the pre-generated selection schedule, which does not depend on the data."""
    def worst_eps(sigma):
        worst = 0.0
        for k, c in enumerate(clients):
            rounds = sum(k in sel for sel in schedule)
            if not rounds:
                continue
            batches = batches_per_epoch(public_size(c))   # intended steps; >= executed int(1/q): conservative
            acc = RDPAccountant()
            acc.history = [(sigma, 1.0 / batches, rounds * HP["local_epochs"] * batches)]
            worst = max(worst, acc.get_epsilon(HP["delta"]))
        return worst

    lo, hi = 0.3, 64.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if worst_eps(mid) <= target_eps else (mid, hi)
    return hi


def run_federated(method, clients, test, seed, sigma=1.0, mu=0.0, warmup=None,
                  init_state=None, target_eps=None, return_scores=False):
    """warmup=R: contrastive pretraining only in rounds 1..R (fed_cssl methods).
    init_state: starting weights (e.g. from public pretraining).
    target_eps: calibrate sigma so the worst-case client reaches exactly this epsilon."""
    set_seed(seed)
    X_test, y_test = test
    use_dp, use_cssl, use_mfr = method.endswith("_dp"), method.startswith("fed_cssl"), method.startswith("fed_mfr")
    use_scarf = method.startswith("fed_scarf")
    if not method.startswith("fedprox"):
        mu = 0.0
    K = len(clients)
    # Client selection uses only Python's RNG, so drawing it up front gives the same sequence.
    schedule = [random.sample(range(K), max(1, int(HP["client_fraction"] * K))) for _ in range(HP["rounds"])]
    if use_dp and target_eps is not None:
        sigma = calibrate_sigma(clients, schedule, target_eps)
    model_cls = FedMFRModel if use_mfr else FedCSSLModel
    model = model_cls(clients[0]["X_l"].shape[1], HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
    if init_state is not None:
        model.load_state_dict(init_state)
    accs = {k: (RDPAccountant(), PRVAccountant()) for k in range(K)} if use_dp else {}
    log = {k: {"n_labeled": int(len(c["y_l"])), "public_size": int(public_size(c)), "n_unlabeled": int(len(c["X_u"])),
               "attack_frac_labeled": float(np.mean(c["y_l"])), "rounds_selected": 0, "dp_steps": 0}
           for k, c in enumerate(clients)}
    history = []
    for rnd, selected in enumerate(schedule, start=1):
        global_params = [p.detach().clone() for p in supervised_params(model)]
        states, sizes = [], []
        for k in selected:
            local = copy.deepcopy(model)
            if (use_cssl or use_mfr or use_scarf) and (warmup is None or rnd <= warmup):
                (mfr_pretrain if use_mfr else scarf_pretrain if use_scarf else cssl_pretrain)(local, clients[k]["X_u"])
            steps = supervised(local, clients[k]["X_l"], clients[k]["y_l"], mu=mu,
                               global_params=global_params,
                               dp={"sigma": sigma} if use_dp else None,
                               accountants=accs.get(k, ()), public_size=public_size(clients[k]))
            log[k]["rounds_selected"] += 1
            log[k]["dp_steps"] += steps if use_dp else 0
            states.append(copy.deepcopy(local.state_dict()))
            sizes.append(public_size(clients[k]))  # public aggregation weight
        model.load_state_dict(average(states, sizes))
        m = evaluate(model, X_test, y_test)
        history.append({"round": rnd, "f1": m["f1"], "auc": m["auc"], "fpr": m["fpr"]})
    out = {"method": method, "seed": seed, "sigma": sigma if use_dp else None, "mu": mu,
           "warmup": warmup if (use_cssl or use_mfr or use_scarf) else None, "target_eps": target_eps,
           "released_round": HP["rounds"], **evaluate(model, X_test, y_test, return_scores),
           "history": history, "clients": log}
    if use_dp:
        for k, (rdp, prv) in accs.items():
            if log[k]["dp_steps"]:
                # Opacus' DPDataLoader samples with rate 1/len(loader) = 1/ceil(n/B).
                log[k]["sample_rate"] = sampling_rate(log[k]["public_size"])
                log[k]["eps_rdp"] = float(rdp.get_epsilon(HP["delta"]))
                log[k]["eps_prv"] = float(prv.get_epsilon(HP["delta"]))
        eps = [c["eps_rdp"] for c in log.values() if "eps_rdp" in c]
        out.update({"epsilon_worst": max(eps), "epsilon_mean": float(np.mean(eps)),
                    "epsilon_worst_prv": max(c["eps_prv"] for c in log.values() if "eps_prv" in c),
                    "delta": HP["delta"]})
    return out


def run_centralized(train, test, seed, epochs=30):
    set_seed(seed)
    X, y = train
    model = FedCSSLModel(X.shape[1], HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
    for _ in range(epochs):
        supervised(model, X, y)
    return {"method": "centralized", "seed": seed, **evaluate(model, *test)}
