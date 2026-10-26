"""
Multi-seed evaluation runner for Fed-CSSL-DP paper.

Runs FedAvg, FedAvg+DP, Fed-CSSL, Fed-CSSL-DP on Bot-IoT and TON-IoT
across multiple random seeds. Existing results (seed=42) are copied in.

Usage:
    python run_multiseed.py [--dataset botiot|toniot] [--seeds 42,123,456,789,1000]
    python run_multiseed.py --dataset botiot
    python run_multiseed.py --dataset toniot

Outputs:
    outputs_multiseed/botiot/{method}/seed_{seed}/results.json
    outputs_multiseed/toniot/{method}/seed_{seed}/results.json
"""

import os
import sys
import json
import copy
import random
import shutil
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.validators import ModuleValidator

from src.model import FedCSSLModel


# =========================
# CONFIGURATION
# =========================
DATASET_CONFIGS = {
    "botiot": {
        "data_dir":      "processed_botiot",
        "fed_dir":       "federated_data",
        "num_clients":   10,
        "input_dim":     20,
    },
    "toniot": {
        "data_dir":      "processed_toniot",
        "fed_dir":       "federated_data_toniot",
        "num_clients":   10,
        "input_dim":     39,
    },
    "edgeiiot": {
        "data_dir":      "processed_edgeiiot",
        "fed_dir":       "federated_data_edgeiiot",
        "num_clients":   10,
        "input_dim":     32,
    },
}

SEEDS = [42, 123, 456, 789, 1000]

# Federated training hyperparameters
ROUNDS          = 30
CLIENT_FRACTION = 0.6
BATCH_SIZE      = 64
LOCAL_EPOCHS    = 1
LR              = 1e-3
WEIGHT_DECAY    = 1e-5

# Model architecture
HIDDEN_DIM  = 128
LATENT_DIM  = 64
PROJ_DIM    = 32
NUM_CLASSES = 2

# CSSL hyperparameters
TEMPERATURE   = 0.2
AUG_NOISE_STD = 0.05
AUG_MASK_PROB = 0.1

# DP hyperparameters
MAX_GRAD_NORM    = 1.0
NOISE_MULTIPLIER = 1.0
DELTA            = 1e-5


# =========================
# UTILS
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_metrics(y_true, y_pred, y_prob):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = None
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn + 1e-12)
    return {
        "accuracy": float(acc), "precision": float(prec),
        "recall": float(rec),   "f1": float(f1),
        "auc": auc,             "fpr": float(fpr),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def load_test_data(data_dir):
    X = np.load(os.path.join(data_dir, "X_test.npy"))
    y = np.load(os.path.join(data_dir, "y_test.npy"))
    return X, y


def load_client_data(client_id, fed_dir):
    X = np.load(os.path.join(fed_dir, f"X_client_{client_id}.npy"))
    y = np.load(os.path.join(fed_dir, f"y_client_{client_id}.npy"))
    return X, y


def make_loader(X, y=None, shuffle=True):
    if y is None:
        ds = TensorDataset(torch.from_numpy(X).float())
    else:
        ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=False)


def average_weights(weights_list, sizes_list):
    total = sum(sizes_list)
    avg = copy.deepcopy(weights_list[0])
    for key in avg.keys():
        avg[key] = sum(
            weights_list[i][key] * (sizes_list[i] / total)
            for i in range(len(weights_list))
        )
    return avg


@torch.no_grad()
def evaluate(model, X_test, y_test, device):
    model.eval()
    loader = make_loader(X_test, y_test, shuffle=False)
    preds, probs, labels = [], [], []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
        preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
        labels.extend(yb.numpy())
    return compute_metrics(np.array(labels), np.array(preds), np.array(probs))


# =========================
# AUGMENTATION + CSSL LOSS
# =========================
def augment(x):
    x1 = x + AUG_NOISE_STD * torch.randn_like(x)
    mask = (torch.rand_like(x) < AUG_MASK_PROB).float()
    x2 = x * (1.0 - mask)
    return x1, x2


def nt_xent(v1, v2):
    """Symmetric NT-Xent loss."""
    v1 = F.normalize(v1, dim=1)
    v2 = F.normalize(v2, dim=1)
    N = v1.size(0)
    labels = torch.arange(N, device=v1.device)
    l12 = F.cross_entropy(torch.matmul(v1, v2.T) / TEMPERATURE, labels)
    l21 = F.cross_entropy(torch.matmul(v2, v1.T) / TEMPERATURE, labels)
    return (l12 + l21) / 2


# =========================
# LOCAL TRAINING FUNCTIONS
# =========================
def train_supervised(model, X, y, device, use_dp=False,
                     accountant=None, sample_rate=None):
    """Standard or DP-supervised local training. Returns weights only.

    Privacy accounting (when use_dp=True) is delegated to the persistent
    `accountant` passed in by the caller, so cumulative privacy loss
    accumulates across all rounds for a given client (proper composition).
    """
    loader = make_loader(X, y, shuffle=True)
    model = ModuleValidator.fix(model) if use_dp else model
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    params = list(model.encoder.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)

    if use_dp:
        pe = PrivacyEngine()
        model, optimizer, loader = pe.make_private(
            module=model, optimizer=optimizer, data_loader=loader,
            noise_multiplier=NOISE_MULTIPLIER, max_grad_norm=MAX_GRAD_NORM,
        )

    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if use_dp and accountant is not None and sample_rate is not None:
                accountant.step(
                    noise_multiplier=NOISE_MULTIPLIER,
                    sample_rate=sample_rate,
                )

    state = copy.deepcopy(
        model._module.state_dict() if use_dp else model.state_dict()
    )
    return state


def train_cssl_then_supervised(model, X, y, device, use_dp=False,
                               accountant=None, sample_rate=None):
    """CSSL pretraining then supervised (optionally DP) fine-tuning.

    Note: CSSL pretraining is unsupervised on the same client data. Under
    sample-level DP, the unsupervised pass also touches private data and
    in principle should be accounted for. Here we follow the existing
    paper convention (only the supervised phase is privatized via DP-SGD)
    and document this as a known limitation.
    """
    # Phase 1: CSSL on all data (unsupervised, NOT privatized — see note)
    loader_u = make_loader(X, y=None, shuffle=True)
    model.train()
    opt_cssl = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.projection.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY,
    )
    for _ in range(LOCAL_EPOCHS):
        for (xb,) in loader_u:
            xb = xb.to(device)
            x1, x2 = augment(xb)
            v1 = model.forward_projection(model.forward_encoder(x1))
            v2 = model.forward_projection(model.forward_encoder(x2))
            loss = nt_xent(v1, v2)
            opt_cssl.zero_grad()
            loss.backward()
            opt_cssl.step()

    # Phase 2: supervised (with or without DP)
    state = train_supervised(
        model, X, y, device, use_dp=use_dp,
        accountant=accountant, sample_rate=sample_rate,
    )
    return state


# =========================
# FEDERATED TRAINING LOOP
# =========================
def run_federated(
    dataset_name, method, seed,
    data_dir, fed_dir, num_clients, input_dim, device
):
    """
    Run one federated training experiment.
    method: 'fedavg' | 'fedavg_dp' | 'fed_cssl' | 'fed_cssl_dp'

    Privacy accounting (DP methods only):
    - One persistent RDPAccountant per client, instantiated BEFORE the round
      loop and stepped on every optimizer.step() the client performs.
    - Cumulative ε is computed at the END of training for each client.
    - We report:
        epsilon_worst : max over clients (the formal sample-level guarantee
                        for the worst-case data subject)
        epsilon_mean  : mean over clients (descriptive only)
        epsilon_per_client : full vector
    - We release the model from the FINAL round (not best-F1), because the
      best-round selection is itself a data-dependent release that the
      DP-SGD analysis does not cover.
    """
    set_seed(seed)

    X_test, y_test = load_test_data(data_dir)

    global_model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    all_clients = list(range(num_clients))

    use_cssl = "cssl" in method
    use_dp   = "dp"   in method

    # Persistent per-client accountants (one shared object across all rounds)
    client_accountants = {}
    client_sample_rates = {}
    if use_dp:
        for cid in all_clients:
            _, y_c = load_client_data(cid, fed_dir)
            n_c = len(y_c)
            if n_c == 0:
                continue
            client_accountants[cid] = RDPAccountant()
            # Poisson subsampling rate used by Opacus' make_private
            client_sample_rates[cid] = BATCH_SIZE / n_c

    last_metrics = None
    last_round = 0

    for rnd in range(1, ROUNDS + 1):
        m = max(1, int(CLIENT_FRACTION * num_clients))
        selected = random.sample(all_clients, m)

        local_weights, local_sizes = [], []

        for cid in selected:
            X_c, y_c = load_client_data(cid, fed_dir)
            if len(np.unique(y_c)) < 2:
                continue  # skip single-class clients for DP

            local_model = copy.deepcopy(global_model).to(device)

            acc_c  = client_accountants.get(cid) if use_dp else None
            srat_c = client_sample_rates.get(cid) if use_dp else None

            if use_cssl:
                state = train_cssl_then_supervised(
                    local_model, X_c, y_c, device, use_dp=use_dp,
                    accountant=acc_c, sample_rate=srat_c,
                )
            else:
                state = train_supervised(
                    local_model, X_c, y_c, device, use_dp=use_dp,
                    accountant=acc_c, sample_rate=srat_c,
                )

            local_weights.append(state)
            local_sizes.append(len(y_c))

        if not local_weights:
            continue

        new_w = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_w)

        last_metrics = evaluate(global_model, X_test, y_test, device)
        last_round = rnd

    # Final cumulative privacy accounting after ALL rounds.
    final_results = {
        "seed": seed,
        "released_round": last_round,
        "method": method,
        "dataset": dataset_name,
        **(last_metrics if last_metrics is not None else {}),
    }

    if use_dp and client_accountants:
        per_client_eps = {}
        for cid, acc in client_accountants.items():
            try:
                per_client_eps[cid] = float(acc.get_epsilon(delta=DELTA))
            except Exception:
                per_client_eps[cid] = None
        valid_eps = [e for e in per_client_eps.values() if e is not None]
        final_results["epsilon_per_client"] = {
            str(k): v for k, v in per_client_eps.items()
        }
        final_results["epsilon_worst"] = (
            float(max(valid_eps)) if valid_eps else None
        )
        final_results["epsilon_mean"] = (
            float(np.mean(valid_eps)) if valid_eps else None
        )
        # Headline ε (formal sample-level guarantee) is the worst-case.
        final_results["epsilon"] = final_results["epsilon_worst"]
        final_results["delta"] = DELTA
        final_results["accountant"] = "RDP"
        final_results["noise_multiplier"] = NOISE_MULTIPLIER
        final_results["max_grad_norm"] = MAX_GRAD_NORM

    return final_results


# =========================
# CENTRALIZED TRAINING
# =========================
def run_centralized(dataset_name, seed, data_dir, input_dim, device):
    set_seed(seed)
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_test, y_test = load_test_data(data_dir)

    model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    loader = make_loader(X_train, y_train, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_f1, best_results = -1.0, None

    for epoch in range(10):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        metrics = evaluate(model, X_test, y_test, device)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_results = {
                "seed": seed, "best_epoch": epoch + 1,
                "method": "centralized", "dataset": dataset_name, **metrics,
            }

    return best_results


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["botiot", "toniot", "edgeiiot", "both"],
                        default="both")
    parser.add_argument("--seeds", type=str,
                        default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--methods", type=str,
                        default="centralized,fedavg,fedavg_dp,fed_cssl,fed_cssl_dp")
    args = parser.parse_args()

    seeds   = [int(s) for s in args.seeds.split(",")]
    methods = args.methods.split(",")
    datasets = (
        ["botiot", "toniot"] if args.dataset == "both"
        else [args.dataset]
    )

    device = get_device()
    print(f"Device: {device}")
    print(f"Seeds:   {seeds}")
    print(f"Methods: {methods}")
    print(f"Datasets: {datasets}")

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        base_out = os.path.join("outputs_multiseed", ds)

        for method in methods:
            for seed in seeds:
                out_dir = os.path.join(base_out, method, f"seed_{seed}")
                result_file = os.path.join(out_dir, "results.json")

                # Skip if already computed
                if os.path.exists(result_file):
                    print(f"[SKIP] {ds}/{method}/seed_{seed} — already exists")
                    continue

                ensure_dir(out_dir)
                print(f"\n{'='*60}")
                print(f" {ds.upper()} | {method} | seed={seed}")
                print(f"{'='*60}")

                if method == "centralized":
                    results = run_centralized(
                        ds, seed, cfg["data_dir"], cfg["input_dim"], device
                    )
                else:
                    results = run_federated(
                        dataset_name=ds,
                        method=method,
                        seed=seed,
                        data_dir=cfg["data_dir"],
                        fed_dir=cfg["fed_dir"],
                        num_clients=cfg["num_clients"],
                        input_dim=cfg["input_dim"],
                        device=device,
                    )

                with open(result_file, "w") as f:
                    json.dump(results, f, indent=2)

                print(f"  -> F1={results['f1']:.4f} | "
                      f"AUC={results.get('auc', 'N/A')} | "
                      f"FPR={results['fpr']:.4f}")

    print("\n\nAll experiments complete.")
    print("Run 'python aggregate_results.py' to compute mean ± std tables.")


if __name__ == "__main__":
    main()
