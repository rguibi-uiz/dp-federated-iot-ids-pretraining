"""
Label Scarcity Experiment for Fed-CSSL-DP paper.

Trains Fed-CSSL-DP and FedAvg+DP with varying fractions of labeled data
(5%, 10%, 20%, 50%, 100%) per client. The CSSL pretraining phase always
uses ALL client data (unlabeled), demonstrating the key advantage of
self-supervised representation learning under label scarcity.

Usage:
    python run_label_scarcity.py [--dataset botiot|toniot|both]

Outputs:
    outputs_label_scarcity/{dataset}/{method}/frac_{frac}/results.json
    outputs_label_scarcity/summary_{dataset}.json
    outputs_label_scarcity/latex_table_label_scarcity_{dataset}.tex
    Fed_CSSL_DP/fig_label_scarcity.png
"""

import os
import sys
import json
import copy
import random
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
from opacus.validators import ModuleValidator

from src.model import FedCSSLModel
from src.dp_accounting import (
    init_client_accountants,
    step_client_accountant,
    summarize_client_epsilons,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================
# CONFIGURATION
# =========================
DATASET_CONFIGS = {
    "botiot": {
        "data_dir":    "processed_botiot",
        "fed_dir":     "federated_data",
        "num_clients": 10,
        "input_dim":   20,
    },
    "toniot": {
        "data_dir":    "processed_toniot",
        "fed_dir":     "federated_data_toniot",
        "num_clients": 10,
        "input_dim":   39,
    },
    "edgeiiot": {
        "data_dir":    "processed_edgeiiot",
        "fed_dir":     "federated_data_edgeiiot",
        "num_clients": 10,
        "input_dim":   32,
    },
}

LABEL_FRACTIONS = [0.05, 0.10, 0.20, 0.50, 1.00]
METHODS         = ["fedavg_dp", "fed_cssl_dp"]
SEED            = 42

# Federated hyperparameters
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

BASE_OUT = "outputs_label_scarcity"
FIG_OUT  = "Fed_CSSL_DP/fig_label_scarcity.png"


# =========================
# UTILS
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    v1 = F.normalize(v1, dim=1)
    v2 = F.normalize(v2, dim=1)
    N = v1.size(0)
    labels = torch.arange(N, device=v1.device)
    l12 = F.cross_entropy(torch.matmul(v1, v2.T) / TEMPERATURE, labels)
    l21 = F.cross_entropy(torch.matmul(v2, v1.T) / TEMPERATURE, labels)
    return (l12 + l21) / 2


# =========================
# LOCAL TRAINING
# =========================
def subsample_labeled(X, y, frac, rng):
    """Return a stratified subsample of (X, y) keeping `frac` of labeled data."""
    if frac >= 1.0:
        return X, y
    idx = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        n = max(1, int(len(cls_idx) * frac))
        chosen = rng.choice(cls_idx, size=n, replace=False)
        idx.extend(chosen.tolist())
    idx = np.array(idx)
    rng.shuffle(idx)
    return X[idx], y[idx]


def train_supervised_dp(model, X_all, y_labeled, device):
    """DP-supervised training: labeled subset only for supervision."""
    loader = make_loader(X_all if len(X_all) < 2 else y_labeled,
                         y_labeled, shuffle=True)
    # Use the labeled data loader for supervised training
    loader = make_loader(X_all[:len(y_labeled)], y_labeled, shuffle=True)
    # Correct: use the actual labeled X with labeled y
    Xl = X_all[:len(y_labeled)]
    loader = make_loader(Xl, y_labeled, shuffle=True)

    model = ModuleValidator.fix(model)
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    params = list(model.encoder.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)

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

    epsilon = float(pe.get_epsilon(delta=DELTA))
    state = copy.deepcopy(model._module.state_dict())
    return state, epsilon


def train_cssl_dp(model, X_all, X_labeled, y_labeled, device,
                  accountant=None, sample_rate=None):
    """
    CSSL pretraining on ALL data (unsupervised, NOT private), then DP
    fine-tuning on labeled subset only. Privacy accounting covers the
    supervised fine-tune only — pretraining on unlabeled X is excluded
    from the formal DP guarantee.
    """
    # Phase 1: CSSL on all data (no labels needed) — NOT private
    loader_u = make_loader(X_all, y=None, shuffle=True)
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

    # Phase 2: DP supervised fine-tuning on labeled subset
    loader_sup = make_loader(X_labeled, y_labeled, shuffle=True)
    model = ModuleValidator.fix(model)
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    params = list(model.encoder.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)

    pe = PrivacyEngine()
    model, optimizer, loader_sup = pe.make_private(
        module=model, optimizer=optimizer, data_loader=loader_sup,
        noise_multiplier=NOISE_MULTIPLIER, max_grad_norm=MAX_GRAD_NORM,
    )

    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader_sup:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if accountant is not None and sample_rate is not None:
                step_client_accountant(
                    accountant,
                    noise_multiplier=NOISE_MULTIPLIER,
                    sample_rate=sample_rate,
                )

    state = copy.deepcopy(model._module.state_dict())
    return state


# =========================
# FEDERATED LOOP
# =========================
def run_federated_label_scarcity(
    dataset_name, method, label_frac,
    data_dir, fed_dir, num_clients, input_dim, device
):
    set_seed(SEED)
    rng = np.random.RandomState(SEED)

    X_test, y_test = (
        np.load(os.path.join(data_dir, "X_test.npy")),
        np.load(os.path.join(data_dir, "y_test.npy")),
    )

    global_model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    use_cssl = "cssl" in method
    all_clients = list(range(num_clients))

    # Persistent per-client DP accountants — stepped on every private
    # gradient step across ALL rounds. Sample rate is computed per-client
    # per-round from the LABELED subset size, since DP fine-tune only sees
    # the labeled subsample (CSSL pretraining is excluded from DP scope).
    client_sizes = {
        cid: len(np.load(os.path.join(fed_dir, f"y_client_{cid}.npy")))
        for cid in all_clients
    }
    client_accountants, _ = init_client_accountants(client_sizes, BATCH_SIZE)

    last_metrics, last_round = None, None

    for rnd in range(1, ROUNDS + 1):
        m = max(1, int(CLIENT_FRACTION * num_clients))
        selected = random.sample(all_clients, m)

        local_weights, local_sizes = [], []

        for cid in selected:
            X_c = np.load(os.path.join(fed_dir, f"X_client_{cid}.npy"))
            y_c = np.load(os.path.join(fed_dir, f"y_client_{cid}.npy"))

            if len(np.unique(y_c)) < 2:
                continue  # skip single-class clients for DP

            # Subsample labeled data
            X_labeled, y_labeled = subsample_labeled(X_c, y_c, label_frac, rng)
            if len(np.unique(y_labeled)) < 2:
                continue  # need both classes for cross-entropy

            sample_rate_c = float(BATCH_SIZE) / float(len(y_labeled))
            accountant_c  = client_accountants.get(cid)

            local_model = copy.deepcopy(global_model).to(device)

            if use_cssl:
                # Pretrain on all data, fine-tune on labeled subset
                state = train_cssl_dp(
                    local_model, X_c, X_labeled, y_labeled, device,
                    accountant=accountant_c, sample_rate=sample_rate_c,
                )
            else:
                # FedAvg+DP: train only on labeled subset
                loader_sup = make_loader(X_labeled, y_labeled, shuffle=True)
                local_model = ModuleValidator.fix(local_model).to(device)
                local_model.train()
                criterion = nn.CrossEntropyLoss()
                params = (list(local_model.encoder.parameters()) +
                          list(local_model.classifier.parameters()))
                optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)
                pe = PrivacyEngine()
                local_model, optimizer, loader_sup = pe.make_private(
                    module=local_model, optimizer=optimizer, data_loader=loader_sup,
                    noise_multiplier=NOISE_MULTIPLIER, max_grad_norm=MAX_GRAD_NORM,
                )
                for _ in range(LOCAL_EPOCHS):
                    for xb, yb in loader_sup:
                        xb, yb = xb.to(device), yb.to(device)
                        loss = criterion(local_model(xb), yb)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        if accountant_c is not None:
                            step_client_accountant(
                                accountant_c,
                                noise_multiplier=NOISE_MULTIPLIER,
                                sample_rate=sample_rate_c,
                            )
                state = copy.deepcopy(local_model._module.state_dict())

            local_weights.append(state)
            local_sizes.append(len(y_c))

        if not local_weights:
            continue

        new_w = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_w)

        last_metrics = evaluate(global_model, X_test, y_test, device)
        last_round   = rnd

    if last_metrics is None:
        return None

    final_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
    results = {
        "seed": SEED,
        "released_round": last_round,
        "method": method,
        "dataset": dataset_name,
        "label_frac": label_frac,
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm":    MAX_GRAD_NORM,
        **last_metrics,
        **final_eps,
        "epsilon": final_eps.get("epsilon_worst"),
    }
    return results


# =========================
# TABLE + FIGURE GENERATION
# =========================
def build_latex_table(dataset, summary):
    """Build LaTeX table comparing FedAvg+DP vs Fed-CSSL-DP across label fractions."""
    ds_label = "Bot-IoT" if dataset == "botiot" else "TON-IoT"
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        f"\\caption{{F1-score and privacy budget~$\\varepsilon$ under varying "
        f"label availability on {ds_label}. "
        r"CSSL pretraining uses all client data regardless of labeled fraction.}"
    )
    lines.append(f"\\label{{tab:label_scarcity_{dataset}}}")
    lines.append(r"\begin{tabular}{ccccc}")
    lines.append(r"\hline")
    lines.append(
        r"\textbf{Labeled} & \multicolumn{2}{c}{\textbf{FedAvg+DP}} "
        r"& \multicolumn{2}{c}{\textbf{Fed-CSSL-DP}} \\"
    )
    lines.append(
        r"\textbf{Fraction} & \textbf{F1} & $\boldsymbol{\varepsilon}$ "
        r"& \textbf{F1} & $\boldsymbol{\varepsilon}$ \\"
    )
    lines.append(r"\hline")

    for frac in LABEL_FRACTIONS:
        frac_key = f"{frac:.2f}"
        fa = summary.get("fedavg_dp", {}).get(frac_key, {})
        fc = summary.get("fed_cssl_dp", {}).get(frac_key, {})
        fa_f1  = f"{fa['f1']:.4f}"  if fa.get("f1")  is not None else "--"
        fa_eps = f"{fa['epsilon']:.2f}" if fa.get("epsilon") is not None else "--"
        fc_f1  = f"{fc['f1']:.4f}"  if fc.get("f1")  is not None else "--"
        fc_eps = f"{fc['epsilon']:.2f}" if fc.get("epsilon") is not None else "--"

        # Bold the better F1
        try:
            if float(fc_f1) >= float(fa_f1):
                fc_f1 = f"\\textbf{{{fc_f1}}}"
            else:
                fa_f1 = f"\\textbf{{{fa_f1}}}"
        except ValueError:
            pass

        frac_pct = f"{int(frac * 100)}\\%"
        lines.append(f"{frac_pct} & {fa_f1} & {fa_eps} & {fc_f1} & {fc_eps} \\\\")

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_figure(all_summary):
    """Bar-chart figure: F1 vs label fraction for both datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(
        "Label Scarcity Robustness: F1-score vs.\ Labeled Data Fraction\n"
        "CSSL pretraining uses all (unlabeled+labeled) client data",
        fontsize=11, y=1.02,
    )

    colors = {"fedavg_dp": "#D65F5F", "fed_cssl_dp": "#B47CC7"}
    labels = {"fedavg_dp": "FedAvg+DP", "fed_cssl_dp": "Fed-CSSL-DP"}
    ds_labels = {"botiot": "Bot-IoT", "toniot": "TON-IoT"}
    x = np.arange(len(LABEL_FRACTIONS))
    w = 0.35
    frac_ticks = [f"{int(f*100)}%" for f in LABEL_FRACTIONS]

    for ax, dataset in zip(axes, ["botiot", "toniot"]):
        summary = all_summary.get(dataset, {})
        for offset, method in zip([-w/2, w/2], METHODS):
            f1_vals = []
            for frac in LABEL_FRACTIONS:
                frac_key = f"{frac:.2f}"
                v = summary.get(method, {}).get(frac_key, {}).get("f1")
                f1_vals.append(v if v is not None else 0.0)

            ax.bar(x + offset, f1_vals, w,
                   color=colors[method], label=labels[method],
                   edgecolor="black", linewidth=0.7, zorder=3)
            for xi, fv in zip(x + offset, f1_vals):
                if fv > 0:
                    ax.text(xi, fv + 0.0005, f"{fv:.4f}",
                            ha="center", va="bottom", fontsize=6.5,
                            fontweight="bold", rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(frac_ticks, fontsize=9)
        ax.set_xlabel("Labeled Data Fraction per Client", fontsize=10)
        ax.set_ylabel("F1-score", fontsize=10)
        ax.set_title(ds_labels[dataset], fontsize=11, fontweight="bold")
        ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_OUT, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIG_OUT}")


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["botiot", "toniot", "edgeiiot", "both"], default="both")
    args = parser.parse_args()

    datasets = ["botiot", "toniot"] if args.dataset == "both" else [args.dataset]
    device   = get_device()
    os.makedirs(BASE_OUT, exist_ok=True)

    all_summary = {}

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        summary = {m: {} for m in METHODS}

        for method in METHODS:
            for frac in LABEL_FRACTIONS:
                frac_key = f"{frac:.2f}"
                out_dir  = os.path.join(BASE_OUT, ds, method, f"frac_{frac_key}")
                result_f = os.path.join(out_dir, "results.json")

                if os.path.exists(result_f):
                    print(f"[SKIP] {ds}/{method}/frac={frac_key} — already exists")
                    with open(result_f) as f:
                        results = json.load(f)
                else:
                    os.makedirs(out_dir, exist_ok=True)
                    print(f"\n{'='*60}")
                    print(f" {ds.upper()} | {method} | labeled={frac_key}")
                    print(f"{'='*60}")

                    results = run_federated_label_scarcity(
                        dataset_name=ds,
                        method=method,
                        label_frac=frac,
                        data_dir=cfg["data_dir"],
                        fed_dir=cfg["fed_dir"],
                        num_clients=cfg["num_clients"],
                        input_dim=cfg["input_dim"],
                        device=device,
                    )

                    if results is not None:
                        with open(result_f, "w") as f:
                            json.dump(results, f, indent=2)
                        print(f"  -> F1={results['f1']:.4f}  ε={results.get('epsilon', '--')}")

                if results:
                    summary[method][frac_key] = {
                        "f1":      results.get("f1"),
                        "fpr":     results.get("fpr"),
                        "epsilon": results.get("epsilon"),
                    }

        all_summary[ds] = summary

        # Save summary JSON
        with open(os.path.join(BASE_OUT, f"summary_{ds}.json"), "w") as f:
            json.dump(summary, f, indent=2)

        # Build and save LaTeX table
        latex = build_latex_table(ds, summary)
        tex_path = os.path.join(BASE_OUT, f"latex_table_label_scarcity_{ds}.tex")
        with open(tex_path, "w") as f:
            f.write(latex)
        print(f"\nLaTeX table saved: {tex_path}")

    # Generate comparison figure across both datasets
    generate_figure(all_summary)

    print("\nAll label-scarcity results saved.")


if __name__ == "__main__":
    main()
