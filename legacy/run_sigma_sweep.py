"""
Privacy-utility sensitivity analysis: sigma sweep for Fed-CSSL-DP paper.

Fixes C = 1.0 and varies sigma in {0.5, 1.0, 1.5} for:
    - FedAvg+DP
    - Fed-CSSL-DP

Reports F1 and epsilon (mean +- std over 5 seeds) per sigma value and dataset.

Outputs:
    outputs_sigma_sweep/{dataset}/{method}/sigma_{s}/seed_{seed}/results.json
    outputs_sigma_sweep/summary_{dataset}.json
    outputs_sigma_sweep/latex_table_sigma_{dataset}.tex

Usage:
    python run_sigma_sweep.py [--dataset botiot|toniot|both]
"""

import os, json, copy, random, argparse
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

SEEDS           = [42, 123, 456, 789, 1000]
SIGMA_VALUES    = [0.5, 1.0, 1.5]
METHODS         = ["fedavg_dp", "fed_cssl_dp"]

MAX_GRAD_NORM = 1.0     # C fixed
DELTA         = 1e-5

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

BASE_OUT = "outputs_sigma_sweep"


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
        "auc":      auc,        "fpr":       float(fpr),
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
# AUGMENTATION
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
def train_supervised_dp(model, X, y, device, noise_multiplier,
                        accountant=None, sample_rate=None):
    loader = make_loader(X, y, shuffle=True)
    model  = ModuleValidator.fix(model).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    params = list(model.encoder.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)

    pe = PrivacyEngine()
    model, optimizer, loader = pe.make_private(
        module=model, optimizer=optimizer, data_loader=loader,
        noise_multiplier=noise_multiplier, max_grad_norm=MAX_GRAD_NORM,
    )

    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            if accountant is not None and sample_rate is not None:
                step_client_accountant(
                    accountant,
                    noise_multiplier=noise_multiplier,
                    sample_rate=sample_rate,
                )

    return copy.deepcopy(model._module.state_dict())


def train_cssl_then_dp(model, X, y, device, noise_multiplier,
                       accountant=None, sample_rate=None):
    # Phase 1: CSSL pretraining (NOT privatized — see Limitations)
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

    # Phase 2: DP-SGD fine-tune (private)
    return train_supervised_dp(
        model, X, y, device, noise_multiplier,
        accountant=accountant, sample_rate=sample_rate,
    )


# =========================
# FEDERATED LOOP
# =========================
def run_federated(dataset_name, method, seed, sigma,
                  data_dir, fed_dir, num_clients, input_dim, device):
    set_seed(seed)

    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    global_model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    all_clients = list(range(num_clients))
    use_cssl = "cssl" in method

    # Persistent per-client DP accountants for this specific
    # (dataset, method, seed, sigma) run. Stepped on every private
    # gradient step across ALL rounds so composition is correct at
    # the sweep's sigma value.
    client_sizes = {
        cid: len(np.load(os.path.join(fed_dir, f"y_client_{cid}.npy")))
        for cid in all_clients
    }
    client_accountants, client_sample_rates = init_client_accountants(
        client_sizes, BATCH_SIZE
    )

    last_metrics = None
    last_round   = 0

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

            if use_cssl:
                state = train_cssl_then_dp(
                    local_model, X_c, y_c, device, sigma,
                    accountant=client_accountants.get(cid),
                    sample_rate=client_sample_rates.get(cid),
                )
            else:
                state = train_supervised_dp(
                    local_model, X_c, y_c, device, sigma,
                    accountant=client_accountants.get(cid),
                    sample_rate=client_sample_rates.get(cid),
                )

            local_weights.append(state)
            local_sizes.append(len(y_c))

        if not local_weights:
            continue

        new_w = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_w)

        metrics      = evaluate(global_model, X_test, y_test, device)
        last_metrics = metrics
        last_round   = rnd

    # Final-round release — best-F1 selection is data-dependent and
    # NOT covered by the DP-SGD analysis.
    final_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
    results = {
        "seed":             seed,
        "released_round":   last_round,
        "dataset":          dataset_name,
        "method":           method,
        "sigma":            sigma,
        "noise_multiplier": sigma,
        "max_grad_norm":    MAX_GRAD_NORM,
        **(last_metrics if last_metrics is not None else {}),
        **final_eps,
        "epsilon":          final_eps.get("epsilon_worst"),
    }
    return results


# =========================
# AGGREGATION
# =========================
def compute_stats(runs, metric):
    vals = [r[metric] for r in runs if r.get(metric) is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def fmt(mean, std, dec=4):
    if mean is None:
        return "--"
    return f"{mean:.{dec}f} $\\pm$ {std:.{dec}f}"


def build_summary(dataset, seeds):
    """Returns summary[method][sigma_str] = {f1: {mean, std}, epsilon: {mean, std}}"""
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for sigma in SIGMA_VALUES:
            sigma_str = str(sigma)
            runs = []
            for seed in seeds:
                path = os.path.join(
                    BASE_OUT, dataset, method,
                    f"sigma_{sigma_str}", f"seed_{seed}", "results.json"
                )
                if os.path.exists(path):
                    with open(path) as f:
                        runs.append(json.load(f))
                else:
                    print(f"  [WARN] missing {path}")
            entry = {"n_seeds": len(runs)}
            for metric in ["f1", "auc", "fpr", "accuracy", "precision", "recall"]:
                m, s = compute_stats(runs, metric)
                entry[metric] = {"mean": m, "std": s}
            eps_vals = [r["epsilon"] for r in runs if "epsilon" in r]
            if eps_vals:
                entry["epsilon"] = {
                    "mean": float(np.mean(eps_vals)),
                    "std":  float(np.std(eps_vals)),
                }
            summary[method][sigma_str] = entry
    return summary


def build_latex_table(summary, dataset):
    ds_label = {"botiot": "Bot-IoT", "toniot": "TON-IoT",
                "edgeiiot": "Edge-IIoTset"}.get(dataset, dataset)
    caption = (
        f"Privacy--utility sensitivity to the noise multiplier $\\sigma$ on {ds_label} "
        f"($C=1.0$ fixed; mean $\\pm$ std across 5 seeds). "
        f"$\\varepsilon_{{\\mathrm{{worst}}}}$ is the cumulative worst-case "
        f"per-client privacy loss at the released (final) round, "
        f"$\\delta=10^{{-5}}$, RDP accountant."
    )
    label = f"tab:sigma_{dataset}"

    method_labels = {"fedavg_dp": "FedAvg+DP", "fed_cssl_dp": "Fed-CSSL-DP"}
    rows = []
    for method, display in method_labels.items():
        for sigma in SIGMA_VALUES:
            e = summary.get(method, {}).get(str(sigma), {})
            f1_m = e.get("f1", {}).get("mean")
            f1_s = e.get("f1", {}).get("std")
            eps_m = e.get("epsilon", {}).get("mean")
            eps_s = e.get("epsilon", {}).get("std")
            row = (
                f"{display} & ${sigma}$ & "
                f"{fmt(f1_m, f1_s)} & "
                f"{'--' if eps_m is None else f'{eps_m:.2f} $\\pm$ {eps_s:.2f}'} \\\\"
            )
            rows.append(row)
        rows.append("\\hline")  # separator between methods

    tex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\begin{tabular}{llcc}\n"
        "\\hline\n"
        "\\textbf{Method} & $\\boldsymbol{\\sigma}$ & "
        "\\textbf{F1-score} & $\\boldsymbol{\\varepsilon_{\\mathrm{worst}}}$ \\\\\n"
        "\\hline\n"
        + "\n".join(rows) + "\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    return tex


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
    print(f"Device: {device}  |  C={MAX_GRAD_NORM}  |  sigma sweep={SIGMA_VALUES}")

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        for method in METHODS:
            for sigma in SIGMA_VALUES:
                sigma_str = str(sigma)
                for seed in SEEDS:
                    out_dir = os.path.join(
                        BASE_OUT, ds, method, f"sigma_{sigma_str}", f"seed_{seed}"
                    )
                    result_path = os.path.join(out_dir, "results.json")
                    if os.path.exists(result_path):
                        print(f"  [SKIP] {ds}/{method}/sigma={sigma}/seed={seed}")
                        continue

                    print(f"  Running {ds}/{method}/sigma={sigma}/seed={seed} ...")
                    results = run_federated(
                        dataset_name=ds, method=method, seed=seed, sigma=sigma,
                        data_dir=cfg["data_dir"], fed_dir=cfg["fed_dir"],
                        num_clients=cfg["num_clients"], input_dim=cfg["input_dim"],
                        device=device,
                    )
                    os.makedirs(out_dir, exist_ok=True)
                    with open(result_path, "w") as f:
                        json.dump(results, f, indent=2)
                    print(f"    F1={results['f1']:.4f}  eps={results.get('epsilon','--')}")

        # Aggregate
        print(f"\nAggregating sigma sweep for {ds} ...")
        summary = build_summary(ds, SEEDS)
        summary_path = os.path.join(BASE_OUT, f"summary_{ds}.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved {summary_path}")

        tex = build_latex_table(summary, ds)
        tex_path = os.path.join(BASE_OUT, f"latex_table_sigma_{ds}.tex")
        with open(tex_path, "w") as f:
            f.write(tex)
        print(f"  Saved {tex_path}")

        # Print readable summary
        print(f"\n  Sigma sweep summary — {ds}")
        print(f"  {'Method':15s}  {'sigma':6s}  {'F1':20s}  {'eps':10s}")
        for method in METHODS:
            for sigma in SIGMA_VALUES:
                e = summary[method].get(str(sigma), {})
                f1  = e.get("f1", {})
                eps = e.get("epsilon", {})
                print(f"  {method:15s}  {sigma:6.2f}  "
                      f"F1={f1.get('mean',0):.4f}±{f1.get('std',0):.4f}  "
                      f"eps={eps.get('mean','--')}")


if __name__ == "__main__":
    main()
