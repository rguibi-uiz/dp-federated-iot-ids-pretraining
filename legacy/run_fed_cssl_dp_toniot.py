import os
import json
import copy
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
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
FEDERATED_DIR = "federated_data_toniot"
DATA_DIR = "processed_toniot"
OUTPUT_DIR = "outputs_fed_cssl_dp_toniot"

NUM_CLIENTS = 10
ROUNDS = 30
CLIENT_FRACTION = 0.6

# Local training
LOCAL_EPOCHS_CSSL = 1
LOCAL_EPOCHS_SUP = 1
BATCH_SIZE = 64

# Learning rates
LR_CSSL = 1e-3
LR_SUP = 1e-3
WEIGHT_DECAY = 1e-5

# Model
HIDDEN_DIM = 128
LATENT_DIM = 64
PROJ_DIM = 32
NUM_CLASSES = 2

# Contrastive learning
TEMPERATURE = 0.2
AUG_NOISE_STD = 0.05
AUG_MASK_PROB = 0.1

# Differential Privacy
MAX_GRAD_NORM = 1.0
NOISE_MULTIPLIER = 1.0
DELTA = 1e-5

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
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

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
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_curves(history, output_dir):
    rounds = history["round"]

    plt.figure()
    plt.plot(rounds, history["test_accuracy"], label="Accuracy")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_curve.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(rounds, history["test_f1"], label="F1-score")
    plt.xlabel("Round")
    plt.ylabel("F1-score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "f1_curve.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(rounds, history["test_auc"], label="AUC")
    plt.xlabel("Round")
    plt.ylabel("AUC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "auc_curve.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(rounds, history["test_fpr"], label="FPR")
    plt.xlabel("Round")
    plt.ylabel("False Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fpr_curve.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(rounds, history["epsilon"], label="Epsilon")
    plt.xlabel("Round")
    plt.ylabel("Privacy budget ε")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "epsilon_curve.png"), dpi=200)
    plt.close()


# =========================
# DATA
# =========================
def load_test_data():
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    print("Loaded global test set:")
    print("  X_test:", X_test.shape)
    print("  y_test:", y_test.shape)

    return X_test, y_test


def load_client_data(client_id):
    X = np.load(os.path.join(FEDERATED_DIR, f"X_client_{client_id}.npy"))
    y = np.load(os.path.join(FEDERATED_DIR, f"y_client_{client_id}.npy"))
    return X, y


def create_loader(X, y=None, batch_size=64, shuffle=True):
    if y is None:
        dataset = TensorDataset(torch.from_numpy(X).float())
    else:
        dataset = TensorDataset(
            torch.from_numpy(X).float(),
            torch.from_numpy(y).long()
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

    logits = torch.matmul(v1, v2.T) / temperature
    labels = torch.arange(v1.size(0), device=v1.device)

    loss = F.cross_entropy(logits, labels)
    return loss


def local_cssl_pretrain(model, X_client, device):
    model.train()

    loader = create_loader(X_client, y=None, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.projection.parameters()),
        lr=LR_CSSL,
        weight_decay=WEIGHT_DECAY,
    )

    for _ in range(LOCAL_EPOCHS_CSSL):
        for (xb,) in loader:
            xb = xb.to(device)

            x1, x2 = augment_batch(
                xb,
                noise_std=AUG_NOISE_STD,
                mask_prob=AUG_MASK_PROB
            )

            z1 = model.forward_encoder(x1)
            z2 = model.forward_encoder(x2)

            v1 = model.forward_projection(z1)
            v2 = model.forward_projection(z2)

            loss = info_nce_loss(v1, v2, temperature=TEMPERATURE)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# =========================
# DP SUPERVISED FINE-TUNING
# =========================
def local_dp_finetune(model, X_client, y_client, device,
                      accountant=None, sample_rate=None):
    """Supervised DP fine-tune.

    Privacy accounting is delegated to the persistent `accountant`
    (created once per client before the round loop) and stepped after
    every optimizer.step() so composition across rounds is correct.
    Scope: supervised fine-tune only; CSSL pretraining is NOT private.
    """
    loader = create_loader(X_client, y_client, batch_size=BATCH_SIZE, shuffle=True)

    model = ModuleValidator.fix(model)
    model = model.to(device)
    model.train()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.classifier.parameters()),
        lr=LR_SUP,
        weight_decay=WEIGHT_DECAY,
    )

    privacy_engine = PrivacyEngine()

    model, optimizer, loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        noise_multiplier=NOISE_MULTIPLIER,
        max_grad_norm=MAX_GRAD_NORM,
    )

    for _ in range(LOCAL_EPOCHS_SUP):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)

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

    all_preds = []
    all_probs = []
    all_labels = []

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        logits = model(xb)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(yb.cpu().numpy())

    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )
    return metrics


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)
    ensure_dir(OUTPUT_DIR)

    device = get_device()
    print("Using device:", device)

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
        "round": [],
        "test_accuracy": [],
        "test_precision": [],
        "test_recall": [],
        "test_f1": [],
        "test_auc": [],
        "test_fpr": [],
        "epsilon": [],
    }

    last_metrics, last_round = None, None

    all_client_ids = list(range(NUM_CLIENTS))

    # Persistent per-client DP accountants — stepped on every private
    # gradient step across ALL rounds. Scope: supervised fine-tune only;
    # CSSL pretraining is NOT private and excluded from accounting.
    client_sizes = {
        cid: len(np.load(os.path.join(FEDERATED_DIR, f"y_client_{cid}.npy")))
        for cid in all_client_ids
    }
    client_accountants, client_sample_rates = init_client_accountants(
        client_sizes, BATCH_SIZE
    )

    # Round 0 evaluation
    metrics = evaluate(global_model, X_test, y_test, device)
    history["round"].append(0)
    history["test_accuracy"].append(metrics["accuracy"])
    history["test_precision"].append(metrics["precision"])
    history["test_recall"].append(metrics["recall"])
    history["test_f1"].append(metrics["f1"])
    history["test_auc"].append(metrics["auc"] if metrics["auc"] is not None else 0.0)
    history["test_fpr"].append(metrics["fpr"])
    history["epsilon"].append(0.0)

    auc0 = metrics["auc"] if metrics["auc"] is not None else 0.0
    print(f"Round 0 | Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | AUC={auc0:.4f}")

    for rnd in range(1, ROUNDS + 1):
        m = max(1, int(CLIENT_FRACTION * NUM_CLIENTS))
        selected_clients = random.sample(all_client_ids, m)

        print(f"\n=== Round {rnd}/{ROUNDS} ===")
        print("Selected clients:", selected_clients)

        local_weights = []
        local_sizes = []

        for client_id in selected_clients:
            X_client, y_client = load_client_data(client_id)

            local_model = copy.deepcopy(global_model).to(device)

            # Phase 1: local CSSL pretraining (NOT private)
            local_cssl_pretrain(local_model, X_client, device)

            # Phase 2: local DP fine-tuning
            updated_weights = local_dp_finetune(
                local_model, X_client, y_client, device,
                accountant=client_accountants.get(client_id),
                sample_rate=client_sample_rates.get(client_id),
            )

            local_weights.append(updated_weights)
            local_sizes.append(len(y_client))

            unique, counts = np.unique(y_client, return_counts=True)
            dist = {int(k): int(v) for k, v in zip(unique, counts)}
            print(
                f"  Client {client_id}: {len(y_client)} samples | {dist}"
            )

        # FedAvg aggregation
        new_global_weights = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_global_weights)

        # Evaluate
        metrics = evaluate(global_model, X_test, y_test, device)
        running_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
        round_epsilon = running_eps.get("epsilon_mean") or 0.0  # cumulative ε_mean across clients so far

        history["round"].append(rnd)
        history["test_accuracy"].append(metrics["accuracy"])
        history["test_precision"].append(metrics["precision"])
        history["test_recall"].append(metrics["recall"])
        history["test_f1"].append(metrics["f1"])
        history["test_auc"].append(metrics["auc"] if metrics["auc"] is not None else 0.0)
        history["test_fpr"].append(metrics["fpr"])
        history["epsilon"].append(round_epsilon)

        last_metrics = metrics
        last_round   = rnd

        aucv = metrics["auc"] if metrics["auc"] is not None else 0.0
        print(
            f"Round {rnd} | "
            f"Acc={metrics['accuracy']:.4f} | "
            f"Prec={metrics['precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"AUC={aucv:.4f} | "
            f"FPR={metrics['fpr']:.4f} | "
            f"ε_mean(cumul)={round_epsilon:.4f}"
        )

    final_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
    final_results = {
        "seed": SEED,
        "released_round": last_round,
        "dp_scope": "supervised_finetune_only",
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm":    MAX_GRAD_NORM,
        **(last_metrics or {}),
        **final_eps,
        "epsilon": final_eps.get("epsilon_worst"),
    }

    torch.save(global_model.state_dict(), os.path.join(OUTPUT_DIR, "final_model.pt"))

    with open(os.path.join(OUTPUT_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(final_results, f, indent=2)

    plot_curves(history, OUTPUT_DIR)

    print("\n===== FINAL FED-CSSL-DP RESULTS =====")
    for k, v in final_results.items():
        print(f"{k}: {v}")

    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()