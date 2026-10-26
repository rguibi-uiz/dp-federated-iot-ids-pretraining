import os
import json
import copy
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.model import FedCSSLModel


# =========================
# CONFIGURATION
# =========================
FEDERATED_DIR = "federated_data_toniot"
DATA_DIR = "processed_toniot"
OUTPUT_DIR = "outputs_fedavg_toniot"

NUM_CLIENTS = 10
ROUNDS = 30
CLIENT_FRACTION = 0.6     # percentage of clients selected each round
LOCAL_EPOCHS = 1
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

HIDDEN_DIM = 128
LATENT_DIM = 64
PROJ_DIM = 32
NUM_CLASSES = 2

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
    rounds = range(len(history["test_f1"]))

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


# =========================
# DATA LOADING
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


def create_loader(X, y, batch_size=64, shuffle=True):
    dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).long()
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# =========================
# LOCAL TRAINING
# =========================
def local_train(model, X_client, y_client, device):
    model.train()

    loader = create_loader(X_client, y_client, batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    return model.state_dict()


# =========================
# FEDAVG
# =========================
def average_weights(local_weights, local_sizes):
    """
    Weighted FedAvg
    """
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
    }

    best_f1 = -1.0
    best_round = -1
    best_results = None

    all_client_ids = list(range(NUM_CLIENTS))

    # Evaluate round 0
    metrics = evaluate(global_model, X_test, y_test, device)
    history["round"].append(0)
    history["test_accuracy"].append(metrics["accuracy"])
    history["test_precision"].append(metrics["precision"])
    history["test_recall"].append(metrics["recall"])
    history["test_f1"].append(metrics["f1"])
    history["test_auc"].append(metrics["auc"] if metrics["auc"] is not None else 0.0)
    history["test_fpr"].append(metrics["fpr"])

    print(f"Round 0 | Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | AUC={metrics['auc']:.4f}")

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

            updated_weights = local_train(local_model, X_client, y_client, device)

            local_weights.append(copy.deepcopy(updated_weights))
            local_sizes.append(len(y_client))

            unique, counts = np.unique(y_client, return_counts=True)
            dist = {int(k): int(v) for k, v in zip(unique, counts)}
            print(f"  Client {client_id}: {len(y_client)} samples | {dist}")

        # FedAvg aggregation
        new_global_weights = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_global_weights)

        # Evaluate global model
        metrics = evaluate(global_model, X_test, y_test, device)

        history["round"].append(rnd)
        history["test_accuracy"].append(metrics["accuracy"])
        history["test_precision"].append(metrics["precision"])
        history["test_recall"].append(metrics["recall"])
        history["test_f1"].append(metrics["f1"])
        history["test_auc"].append(metrics["auc"] if metrics["auc"] is not None else 0.0)
        history["test_fpr"].append(metrics["fpr"])

        print(
            f"Round {rnd} | "
            f"Acc={metrics['accuracy']:.4f} | "
            f"Prec={metrics['precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"AUC={metrics['auc']:.4f} | "
            f"FPR={metrics['fpr']:.4f}"
        )

        # Save best model
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_round = rnd
            best_results = {
                "best_round": best_round,
                **metrics
            }
            torch.save(global_model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))

    # Save history
    with open(os.path.join(OUTPUT_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Save best results
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(best_results, f, indent=2)

    # Plot curves
    plot_curves(history, OUTPUT_DIR)

    print("\n===== BEST FEDAVG RESULTS =====")
    for k, v in best_results.items():
        print(f"{k}: {v}")

    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()