"""
Ablation Study for Fed-CSSL-DP paper.

Ablates the two data augmentation components used in contrastive pretraining:
  - noise_only : Gaussian noise augmentation only (no masking)
  - mask_only  : Feature masking only (no noise)
  - full       : Both (= Fed-CSSL-DP default)

FedAvg+DP (no pretraining) serves as the "no-CSSL" ablation baseline and is
read directly from outputs_multiseed/{dataset}/fedavg_dp/seed_42/results.json.

Usage:
    python run_ablation.py [--dataset botiot|toniot|both]

Outputs:
    outputs_ablation/{dataset}/{variant}/results.json
    outputs_ablation/summary_{dataset}.json
    outputs_ablation/latex_table_ablation_{dataset}.tex
    Fed_CSSL_DP/fig_ablation.png
"""

import os, sys, json, copy, random, argparse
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

# Ablation variants (name → augmentation config)
VARIANTS = {
    "no_cssl":   None,           # FedAvg+DP — loaded from multiseed results
    "noise_only": {"noise": True,  "mask": False},
    "mask_only":  {"noise": False, "mask": True},
    "full":       {"noise": True,  "mask": True},   # = Fed-CSSL-DP default
}

VARIANT_LABELS = {
    "no_cssl":    "FedAvg+DP (no SSL)",
    "noise_only": "CSSL (noise only)",
    "mask_only":  "CSSL (mask only)",
    "full":       "Fed-CSSL-DP (full)",
}

SEED = 42

ROUNDS          = 30
CLIENT_FRACTION = 0.6
BATCH_SIZE      = 64
LOCAL_EPOCHS    = 1
LR              = 1e-3
WEIGHT_DECAY    = 1e-5

HIDDEN_DIM  = 128
LATENT_DIM  = 64
PROJ_DIM    = 32
NUM_CLASSES = 2

TEMPERATURE   = 0.2
AUG_NOISE_STD = 0.05
AUG_MASK_PROB = 0.1

MAX_GRAD_NORM    = 1.0
NOISE_MULTIPLIER = 1.0
DELTA            = 1e-5

BASE_OUT = "outputs_ablation"
FIG_OUT  = "Fed_CSSL_DP/fig_ablation.png"
MULTISEED_BASE = "outputs_multiseed"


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
        "recall":   float(rec), "f1":        float(f1),
        "auc":      auc,        "fpr":        float(fpr),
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
def augment(x, use_noise=True, use_mask=True):
    if use_noise and use_mask:
        x1 = x + AUG_NOISE_STD * torch.randn_like(x)
        mask = (torch.rand_like(x) < AUG_MASK_PROB).float()
        x2 = x * (1.0 - mask)
    elif use_noise:
        x1 = x + AUG_NOISE_STD * torch.randn_like(x)
        x2 = x + AUG_NOISE_STD * torch.randn_like(x)
    elif use_mask:
        mask1 = (torch.rand_like(x) < AUG_MASK_PROB).float()
        mask2 = (torch.rand_like(x) < AUG_MASK_PROB).float()
        x1 = x * (1.0 - mask1)
        x2 = x * (1.0 - mask2)
    else:
        x1, x2 = x, x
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
def train_local(model, X, y, device, aug_cfg,
                accountant=None, sample_rate=None):
    """
    aug_cfg: None (FedAvg+DP) or dict with keys 'noise', 'mask'.
    Always uses DP for a fair comparison. Privacy accounting covers
    Phase 2 (supervised fine-tune) only — CSSL pretraining is excluded
    from the formal DP guarantee.
    """
    use_cssl = aug_cfg is not None

    if use_cssl:
        # Phase 1: CSSL pretraining (NOT private)
        loader_u = make_loader(X, y=None, shuffle=True)
        model.train()
        opt_cssl = torch.optim.Adam(
            list(model.encoder.parameters()) + list(model.projection.parameters()),
            lr=LR, weight_decay=WEIGHT_DECAY,
        )
        for _ in range(LOCAL_EPOCHS):
            for (xb,) in loader_u:
                xb = xb.to(device)
                x1, x2 = augment(xb,
                                  use_noise=aug_cfg["noise"],
                                  use_mask=aug_cfg["mask"])
                v1 = model.forward_projection(model.forward_encoder(x1))
                v2 = model.forward_projection(model.forward_encoder(x2))
                loss = nt_xent(v1, v2)
                opt_cssl.zero_grad()
                loss.backward()
                opt_cssl.step()

    # Phase 2: DP supervised fine-tuning
    loader_sup = make_loader(X, y, shuffle=True)
    model = ModuleValidator.fix(model).to(device)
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
def run_federated_ablation(dataset_name, aug_cfg, data_dir, fed_dir,
                            num_clients, input_dim, device):
    set_seed(SEED)
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    global_model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    all_clients = list(range(num_clients))

    # Persistent per-client DP accountants — stepped on every private
    # gradient step across ALL rounds. Sample rate uses the FULL local
    # dataset size (Phase 2 supervised loader sees all of (X, y)).
    client_sizes = {
        cid: len(np.load(os.path.join(fed_dir, f"y_client_{cid}.npy")))
        for cid in all_clients
    }
    client_accountants, client_sample_rates = init_client_accountants(
        client_sizes, BATCH_SIZE
    )

    last_metrics, last_round = None, None

    for rnd in range(1, ROUNDS + 1):
        m = max(1, int(CLIENT_FRACTION * num_clients))
        selected = random.sample(all_clients, m)

        local_weights, local_sizes = [], []

        for cid in selected:
            X_c = np.load(os.path.join(fed_dir, f"X_client_{cid}.npy"))
            y_c = np.load(os.path.join(fed_dir, f"y_client_{cid}.npy"))

            if len(np.unique(y_c)) < 2:
                continue

            local_model = copy.deepcopy(global_model).to(device)
            state = train_local(
                local_model, X_c, y_c, device, aug_cfg,
                accountant=client_accountants.get(cid),
                sample_rate=client_sample_rates.get(cid),
            )

            local_weights.append(state)
            local_sizes.append(len(y_c))

        if not local_weights:
            continue

        global_model.load_state_dict(average_weights(local_weights, local_sizes))
        last_metrics = evaluate(global_model, X_test, y_test, device)
        last_round   = rnd

    if last_metrics is None:
        return None

    final_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
    results = {
        "seed": SEED,
        "released_round": last_round,
        "dataset": dataset_name,
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm":    MAX_GRAD_NORM,
        **last_metrics,
        **final_eps,
        "epsilon": final_eps.get("epsilon_worst"),
    }
    return results


# =========================
# TABLE + FIGURE
# =========================
def build_latex_table(dataset, summary):
    ds_label = "Bot-IoT" if dataset == "botiot" else "TON-IoT"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Ablation study on {ds_label}: effect of contrastive augmentation "
        r"strategy on F1-score, FPR, and privacy budget~$\varepsilon$.}",
        f"\\label{{tab:ablation_{dataset}}}",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"\textbf{Variant} & \textbf{F1} & \textbf{FPR} & $\boldsymbol{\varepsilon}$ \\",
        r"\hline",
    ]
    best_f1 = max(
        (v.get("f1", 0) for v in summary.values() if v),
        default=0
    )
    for var, res in summary.items():
        if res is None:
            continue
        f1  = res.get("f1",  None)
        fpr = res.get("fpr", None)
        eps = res.get("epsilon", None)
        f1_str  = f"{f1:.4f}"  if f1  is not None else "--"
        fpr_str = f"{fpr:.4f}" if fpr is not None else "--"
        eps_str = f"{eps:.2f}" if eps is not None else "--"
        if f1 is not None and abs(f1 - best_f1) < 1e-6:
            f1_str = f"\\textbf{{{f1_str}}}"
        label = VARIANT_LABELS.get(var, var)
        if var == "full":
            label = f"\\textbf{{{label}}}"
        lines.append(f"{label} & {f1_str} & {fpr_str} & {eps_str} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_figure(all_summary):
    metrics_to_plot = ["f1", "fpr", "epsilon"]
    metric_labels   = {"f1": "F1-score", "fpr": "FPR", "epsilon": r"$\varepsilon$"}
    ds_labels = {"botiot": "Bot-IoT", "toniot": "TON-IoT"}

    colors = ["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7"]
    x = np.arange(len(VARIANTS))
    w = 0.55

    # Layout: 3 rows (one per metric) x 2 columns (Bot-IoT, TON-IoT)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10))
    fig.suptitle("Ablation Study: Contrastive Augmentation Strategy",
                 fontsize=13, fontweight="bold", y=0.99)

    for col, dataset in enumerate(["botiot", "toniot"]):
        summary = all_summary.get(dataset, {})
        for row, metric in enumerate(metrics_to_plot):
            ax = axes[row, col]
            variants = list(VARIANTS.keys())
            vals = [summary.get(v, {}).get(metric) for v in variants]

            for i, (var, val) in enumerate(zip(variants, vals)):
                if val is None:
                    continue
                bar = ax.bar(i, val, w, color=colors[i],
                             edgecolor="black", linewidth=0.7, zorder=3,
                             label=VARIANT_LABELS[var])
                ax.text(i, val + abs(val) * 0.005 + 1e-5,
                        f"{val:.4f}" if metric != "epsilon" else f"{val:.2f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

            ax.set_xticks(range(len(variants)))
            ax.set_xticklabels(
                [VARIANT_LABELS[v].replace(" (", "\n(") for v in variants],
                fontsize=8, rotation=10, ha="right"
            )
            ax.set_ylabel(metric_labels[metric], fontsize=10)
            ax.set_title(f"{ds_labels[dataset]} — {metric_labels[metric]}",
                         fontsize=10, fontweight="bold")
            ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
            ax.set_axisbelow(True)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(FIG_OUT, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIG_OUT}")


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["botiot", "toniot", "edgeiiot", "both"],
                        default="both")
    args = parser.parse_args()
    datasets = ["botiot", "toniot"] if args.dataset == "both" else [args.dataset]
    device   = get_device()
    os.makedirs(BASE_OUT, exist_ok=True)

    all_summary = {}

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        summary = {}

        for var_name, aug_cfg in VARIANTS.items():
            out_dir  = os.path.join(BASE_OUT, ds, var_name)
            result_f = os.path.join(out_dir, "results.json")

            if var_name == "no_cssl":
                # Reuse seed_42 result from multiseed outputs
                src = os.path.join(MULTISEED_BASE, ds, "fedavg_dp",
                                   f"seed_{SEED}", "results.json")
                if os.path.exists(src):
                    with open(src) as f:
                        results = json.load(f)
                    os.makedirs(out_dir, exist_ok=True)
                    with open(result_f, "w") as f:
                        json.dump(results, f, indent=2)
                    print(f"[COPY] {ds}/no_cssl — F1={results['f1']:.4f}")
                else:
                    print(f"[WARN] missing {src}")
                    results = None
            elif os.path.exists(result_f):
                print(f"[SKIP] {ds}/{var_name} — already exists")
                with open(result_f) as f:
                    results = json.load(f)
            else:
                os.makedirs(out_dir, exist_ok=True)
                print(f"\n{'='*60}")
                print(f" {ds.upper()} | {var_name}")
                print(f"{'='*60}")
                results = run_federated_ablation(
                    dataset_name=ds,
                    aug_cfg=aug_cfg,
                    data_dir=cfg["data_dir"],
                    fed_dir=cfg["fed_dir"],
                    num_clients=cfg["num_clients"],
                    input_dim=cfg["input_dim"],
                    device=device,
                )
                if results:
                    with open(result_f, "w") as f:
                        json.dump(results, f, indent=2)
                    print(f"  -> F1={results['f1']:.4f}  ε={results.get('epsilon','--')}")

            summary[var_name] = {
                "f1":      results.get("f1")      if results else None,
                "fpr":     results.get("fpr")     if results else None,
                "auc":     results.get("auc")     if results else None,
                "epsilon": results.get("epsilon") if results else None,
            }

        all_summary[ds] = summary

        with open(os.path.join(BASE_OUT, f"summary_{ds}.json"), "w") as f:
            json.dump(summary, f, indent=2)

        latex = build_latex_table(ds, summary)
        tex_path = os.path.join(BASE_OUT, f"latex_table_ablation_{ds}.tex")
        with open(tex_path, "w") as f:
            f.write(latex)
        print(f"\nLaTeX table saved: {tex_path}")

    generate_figure(all_summary)
    print("\nAll ablation results saved.")


if __name__ == "__main__":
    main()
