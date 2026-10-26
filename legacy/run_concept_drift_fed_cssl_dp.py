"""
Concept Drift Experiment — Fed-CSSL-DP on Bot-IoT.

Protocol:
  - Phase 1 (rounds 1 to DRIFT_ROUND):   pre-drift  partition (alpha=0.5, seed=42)
  - Phase 2 (rounds DRIFT_ROUND+1 to T): post-drift partition (alpha=0.1, seed=100)

The sudden switch at DRIFT_ROUND simulates IoT network reconfiguration:
new devices join, attack exposure becomes strongly heterogeneous.

Outputs saved to: outputs_drift_fed_cssl_dp/
"""

import os
import json
import copy
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


# =========================
# CONFIGURATION
# =========================
PREDRIFT_DIR  = "federated_data"          # alpha=0.5, seed=42
POSTDRIFT_DIR = "federated_data_postdrift" # alpha=0.1, seed=100
DATA_DIR      = "processed_botiot"
OUTPUT_DIR    = "outputs_drift_fed_cssl_dp"

NUM_CLIENTS      = 10
ROUNDS           = 30
DRIFT_ROUND      = 15          # Drift occurs AFTER this round
CLIENT_FRACTION  = 0.6

LOCAL_EPOCHS_CSSL = 1
LOCAL_EPOCHS_SUP  = 1
BATCH_SIZE        = 64

LR_CSSL      = 1e-3
LR_SUP       = 1e-3
WEIGHT_DECAY = 1e-5

HIDDEN_DIM  = 128
LATENT_DIM  = 64
PROJ_DIM    = 32
NUM_CLASSES = 2

TEMPERATURE    = 0.2
AUG_NOISE_STD  = 0.05
AUG_MASK_PROB  = 0.1

MAX_GRAD_NORM    = 1.0
NOISE_MULTIPLIER = 1.0
DELTA            = 1e-5

SEED = 42


# =========================
# UTILS
# =========================
def set_seed(seed=42):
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
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = None
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn + 1e-12)
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auc": None if auc is None else float(auc),
        "fpr": float(fpr),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


# =========================
# DATA
# =========================
def load_test_data():
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    return X_test, y_test


def load_client_data(client_id, federated_dir):
    X = np.load(os.path.join(federated_dir, f"X_client_{client_id}.npy"))
    y = np.load(os.path.join(federated_dir, f"y_client_{client_id}.npy"))
    return X, y


def create_loader(X, y=None, batch_size=64, shuffle=True):
    if y is None:
        dataset = TensorDataset(torch.from_numpy(X).float())
    else:
        dataset = TensorDataset(
            torch.from_numpy(X).float(),
            torch.from_numpy(y).long(),
        )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


# =========================
# CONTRASTIVE LEARNING
# =========================
def augment_batch(x, noise_std=0.05, mask_prob=0.1):
    x1 = x + noise_std * torch.randn_like(x)
    mask = (torch.rand_like(x) < mask_prob).float()
    x2 = x * (1.0 - mask)
    return x1, x2


def info_nce_loss(v1, v2, temperature=0.2):
    v1 = F.normalize(v1, dim=1)
    v2 = F.normalize(v2, dim=1)
    # Symmetric NT-Xent (both directions)
    labels = torch.arange(v1.size(0), device=v1.device)
    logits_12 = torch.matmul(v1, v2.T) / temperature
    logits_21 = torch.matmul(v2, v1.T) / temperature
    loss = (F.cross_entropy(logits_12, labels) + F.cross_entropy(logits_21, labels)) / 2
    return loss


def local_cssl_pretrain(model, X_client, device):
    model.train()
    loader = create_loader(X_client, y=None, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.projection.parameters()),
        lr=LR_CSSL, weight_decay=WEIGHT_DECAY,
    )
    for _ in range(LOCAL_EPOCHS_CSSL):
        for (xb,) in loader:
            xb = xb.to(device)
            x1, x2 = augment_batch(xb, AUG_NOISE_STD, AUG_MASK_PROB)
            v1 = model.forward_projection(model.forward_encoder(x1))
            v2 = model.forward_projection(model.forward_encoder(x2))
            loss = info_nce_loss(v1, v2, TEMPERATURE)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# =========================
# DP SUPERVISED FINE-TUNING
# =========================
def local_dp_finetune(model, X_client, y_client, device,
                      accountant=None, sample_rate=None):
    """One client's local DP-SGD fine-tune.

    Privacy accounting is delegated to the persistent `accountant`
    (created once per client before the round loop) and stepped after
    every optimizer.step() so composition across rounds is correct.
    Note: the contrastive pretraining step is NOT privatized — the
    formal DP guarantee here covers the supervised fine-tuning only.
    """
    loader = create_loader(X_client, y_client, batch_size=BATCH_SIZE, shuffle=True)
    model = ModuleValidator.fix(model)
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.classifier.parameters()),
        lr=LR_SUP, weight_decay=WEIGHT_DECAY,
    )
    privacy_engine = PrivacyEngine()
    model, optimizer, loader = privacy_engine.make_private(
        module=model, optimizer=optimizer, data_loader=loader,
        noise_multiplier=NOISE_MULTIPLIER, max_grad_norm=MAX_GRAD_NORM,
    )
    for _ in range(LOCAL_EPOCHS_SUP):
        for xb, yb in loader:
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
    return copy.deepcopy(model._module.state_dict())


# =========================
# FEDAVG
# =========================
def average_weights(local_weights, local_sizes):
    total_size = sum(local_sizes)
    avg_weights = copy.deepcopy(local_weights[0])
    for key in avg_weights.keys():
        avg_weights[key] = sum(
            local_weights[i][key] * (local_sizes[i] / total_size)
            for i in range(len(local_weights))
        )
    return avg_weights


# =========================
# EVALUATION
# =========================
@torch.no_grad()
def evaluate(model, X_test, y_test, device):
    model.eval()
    loader = create_loader(X_test, y_test, batch_size=BATCH_SIZE, shuffle=False)
    all_preds, all_probs, all_labels = [], [], []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(yb.numpy())
    return compute_metrics(
        np.array(all_labels), np.array(all_preds), np.array(all_probs)
    )


# =========================
# PLOTTING
# =========================
def plot_drift_curves(history, output_dir, drift_round):
    rounds = history["round"]
    f1s    = history["test_f1"]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rounds, f1s, color="steelblue", linewidth=2, label="Fed-CSSL-DP F1")
    ax.axvline(x=drift_round, color="crimson", linestyle="--", linewidth=1.5,
               label=f"Drift at round {drift_round}")
    ax.axvspan(drift_round, max(rounds), alpha=0.06, color="crimson",
               label="Post-drift phase")
    ax.set_xlabel("Communication Round", fontsize=12)
    ax.set_ylabel("F1-score", fontsize=12)
    ax.set_title("Fed-CSSL-DP: F1-score under Concept Drift (Bot-IoT)", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim([0, 1.02])
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "f1_drift_curve.png"), dpi=200)
    plt.close()

    # Accuracy
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rounds, history["test_accuracy"], color="steelblue", linewidth=2)
    ax.axvline(x=drift_round, color="crimson", linestyle="--", linewidth=1.5)
    ax.axvspan(drift_round, max(rounds), alpha=0.06, color="crimson")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Accuracy")
    ax.set_title("Fed-CSSL-DP: Accuracy under Concept Drift (Bot-IoT)")
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_drift_curve.png"), dpi=200)
    plt.close()

    # FPR
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rounds, history["test_fpr"], color="darkorange", linewidth=2)
    ax.axvline(x=drift_round, color="crimson", linestyle="--", linewidth=1.5)
    ax.axvspan(drift_round, max(rounds), alpha=0.06, color="crimson")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("False Positive Rate")
    ax.set_title("Fed-CSSL-DP: FPR under Concept Drift (Bot-IoT)")
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fpr_drift_curve.png"), dpi=200)
    plt.close()


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)
    ensure_dir(OUTPUT_DIR)
    device = get_device()
    print(f"Device: {device}")

    X_test, y_test = load_test_data()
    input_dim = X_test.shape[1]

    global_model = FedCSSLModel(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM,
        num_classes=NUM_CLASSES,
    ).to(device)

    history = {
        "round": [], "phase": [],
        "test_accuracy": [], "test_precision": [], "test_recall": [],
        "test_f1": [], "test_auc": [], "test_fpr": [], "epsilon": [],
    }

    all_client_ids = list(range(NUM_CLIENTS))

    # Persistent per-client DP accountants — stepped on every private
    # gradient step across ALL rounds (pre- and post-drift). Same
    # clients persist across the drift boundary, so we reuse the same
    # accountants but switch the Poisson sample rate at drift (local
    # dataset sizes differ between alpha=0.5 and alpha=0.1).
    # Scope: supervised fine-tune only; CSSL pretraining is NOT private.
    pre_sizes  = {cid: len(load_client_data(cid, PREDRIFT_DIR)[1])  for cid in all_client_ids}
    post_sizes = {cid: len(load_client_data(cid, POSTDRIFT_DIR)[1]) for cid in all_client_ids}
    client_accountants, pre_sample_rates = init_client_accountants(pre_sizes, BATCH_SIZE)
    post_sample_rates = {
        cid: float(BATCH_SIZE) / float(n)
        for cid, n in post_sizes.items() if n > 0
    }

    # Round 0
    m0 = evaluate(global_model, X_test, y_test, device)
    history["round"].append(0); history["phase"].append("pre")
    history["test_accuracy"].append(m0["accuracy"])
    history["test_precision"].append(m0["precision"])
    history["test_recall"].append(m0["recall"])
    history["test_f1"].append(m0["f1"])
    history["test_auc"].append(m0["auc"] or 0.0)
    history["test_fpr"].append(m0["fpr"])
    history["epsilon"].append(0.0)
    print(f"Round 0 | F1={m0['f1']:.4f} | phase=pre-drift")

    for rnd in range(1, ROUNDS + 1):
        # ---- Select phase and data directory ----
        if rnd <= DRIFT_ROUND:
            phase = "pre"
            fed_dir = PREDRIFT_DIR
        else:
            phase = "post"
            fed_dir = POSTDRIFT_DIR

        if rnd == DRIFT_ROUND + 1:
            print(f"\n{'='*60}")
            print(f"  >>> CONCEPT DRIFT INTRODUCED AT ROUND {rnd} <<<")
            print(f"  Switching: {PREDRIFT_DIR} -> {POSTDRIFT_DIR}")
            print(f"  Dirichlet alpha: 0.5 -> 0.1")
            print(f"{'='*60}\n")

        m = max(1, int(CLIENT_FRACTION * NUM_CLIENTS))
        selected_clients = random.sample(all_client_ids, m)
        print(f"Round {rnd}/{ROUNDS} [{phase}-drift] | clients: {selected_clients}")

        sample_rates_now = pre_sample_rates if phase == "pre" else post_sample_rates

        local_weights, local_sizes = [], []

        for client_id in selected_clients:
            X_client, y_client = load_client_data(client_id, fed_dir)

            # Skip clients with only one class (cannot do DP fine-tuning meaningfully)
            unique_classes = np.unique(y_client)
            if len(unique_classes) < 2:
                print(f"  Client {client_id}: single-class ({unique_classes}) — skipping")
                continue

            local_model = copy.deepcopy(global_model).to(device)

            # Phase 1: CSSL pretraining (NOT privatized — see Limitations)
            local_cssl_pretrain(local_model, X_client, device)

            # Phase 2: DP-SGD supervised fine-tuning (private)
            updated_weights = local_dp_finetune(
                local_model, X_client, y_client, device,
                accountant=client_accountants.get(client_id),
                sample_rate=sample_rates_now.get(client_id),
            )
            local_weights.append(updated_weights)
            local_sizes.append(len(y_client))

            dist = {int(k): int(v) for k, v in zip(*np.unique(y_client, return_counts=True))}
            print(f"  Client {client_id}: {len(y_client)} samples | {dist}")

        if not local_weights:
            print(f"  No valid clients this round — skipping aggregation")
            continue

        new_weights = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_weights)

        metrics     = evaluate(global_model, X_test, y_test, device)
        running_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
        round_eps   = running_eps.get("epsilon_mean") or 0.0  # cumulative ε_mean across clients so far

        history["round"].append(rnd); history["phase"].append(phase)
        history["test_accuracy"].append(metrics["accuracy"])
        history["test_precision"].append(metrics["precision"])
        history["test_recall"].append(metrics["recall"])
        history["test_f1"].append(metrics["f1"])
        history["test_auc"].append(metrics["auc"] or 0.0)
        history["test_fpr"].append(metrics["fpr"])
        history["epsilon"].append(round_eps)

        print(f"  -> Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | "
              f"FPR={metrics['fpr']:.4f} | ε_mean(cumul)={round_eps:.4f}")

    # ---- Compute drift metrics ----
    pre_f1s  = [history["test_f1"][i] for i, p in enumerate(history["phase"]) if p == "pre"]
    post_f1s = [history["test_f1"][i] for i, p in enumerate(history["phase"]) if p == "post"]

    pre_mean  = float(np.mean(pre_f1s))  if pre_f1s  else 0.0
    post_mean = float(np.mean(post_f1s)) if post_f1s else 0.0
    drop      = pre_mean - post_mean if pre_f1s and post_f1s else 0.0

    # Recovery: last 5 post-drift rounds vs first 5 post-drift rounds
    recovery = 0.0
    if len(post_f1s) >= 10:
        early_post = float(np.mean(post_f1s[:5]))
        late_post  = float(np.mean(post_f1s[-5:]))
        recovery   = late_post - early_post

    final_eps = summarize_client_epsilons(client_accountants, delta=DELTA)

    pre_indices  = [i for i, p in enumerate(history["phase"]) if p == "pre"]
    post_indices = [i for i, p in enumerate(history["phase"]) if p == "post"]
    phase_end_f1_predrift  = float(history["test_f1"][pre_indices[-1]])  if pre_indices  else 0.0
    phase_end_f1_postdrift = float(history["test_f1"][post_indices[-1]]) if post_indices else 0.0

    drift_summary = {
        "method": "Fed-CSSL-DP",
        "dataset": "Bot-IoT",
        "drift_round": DRIFT_ROUND,
        "released_round": ROUNDS,
        "predrift_alpha": 0.5,
        "postdrift_alpha": 0.1,
        "phase_end_f1_predrift":  phase_end_f1_predrift,
        "phase_end_f1_postdrift": phase_end_f1_postdrift,
        "mean_f1_predrift":  pre_mean,
        "mean_f1_postdrift": post_mean,
        "f1_drop_at_drift": float(drop),
        "f1_recovery":      float(recovery),
        "final_f1":  float(history["test_f1"][-1]),
        "final_fpr": float(history["test_fpr"][-1]),
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm":    MAX_GRAD_NORM,
        "dp_scope": "supervised_finetune_only",
        **final_eps,
        "epsilon": final_eps.get("epsilon_worst"),
    }

    with open(os.path.join(OUTPUT_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "drift_summary.json"), "w") as f:
        json.dump(drift_summary, f, indent=2)

    plot_drift_curves(history, OUTPUT_DIR, DRIFT_ROUND)
    torch.save(global_model.state_dict(), os.path.join(OUTPUT_DIR, "final_model.pt"))

    print("\n===== CONCEPT DRIFT SUMMARY — Fed-CSSL-DP (Bot-IoT) =====")
    for k, v in drift_summary.items():
        print(f"  {k}: {v}")
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
