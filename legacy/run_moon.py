"""
MOON Baseline for Fed-CSSL-DP paper.

Implements Model-Contrastive Federated Learning (MOON, Li et al. NeurIPS 2021).
Each client uses a model-level contrastive loss that pulls the current local
representation toward the global model representation and away from the
previous local model representation.

Methods:
  moon     — MOON without DP
  moon_dp  — MOON with DP-SGD (Opacus)

Both use the same MLP encoder/classifier as Fed-CSSL-DP for a fair comparison.

Usage:
    python run_moon.py [--dataset botiot|toniot|both]
    python run_moon.py --dataset botiot
    python run_moon.py --dataset toniot

Outputs (per seed):
    outputs_moon/{dataset}/{method}/seed_{seed}/results.json

Aggregated (mean ± std over 5 seeds):
    outputs_moon/summary_{dataset}.json
    outputs_moon/latex_table_moon_{dataset}.tex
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

METHODS = ["moon", "moon_dp"]
SEEDS   = [42, 123, 456, 789, 1000]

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

# MOON hyperparameters
MOON_MU          = 1.0    # contrastive loss weight
MOON_TEMPERATURE = 0.5    # cosine similarity temperature

# DP hyperparameters
MAX_GRAD_NORM    = 1.0
NOISE_MULTIPLIER = 1.0
DELTA            = 1e-5

BASE_OUT       = "outputs_moon"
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
# MOON LOCAL TRAINING
# =========================
def train_moon_local(local_model, global_model, prev_model,
                     X, y, device, use_dp=False,
                     accountant=None, sample_rate=None):
    """
    MOON local training step.

    Loss = CrossEntropy(logits, y)
         + mu * ContrastiveLoss(z_local, z_global, z_prev)

    The contrastive term is computed with cosine similarity:
      L_con = -log[ exp(sim(z_local, z_global) / tau) /
                    (exp(sim(z_local, z_global) / tau) +
                     exp(sim(z_local, z_prev)   / tau)) ]

    Global and previous model outputs are detached (no gradient through them).
    This means Opacus only needs to privatize gradients w.r.t. local_model
    parameters, which is standard DP-SGD compatible.

    When use_dp=True, privacy accounting is delegated to the persistent
    per-client `accountant` passed in by the caller — stepped after every
    optimizer.step() so composition across rounds is correct.
    """
    loader = make_loader(X, y, shuffle=True)

    local_model.train()   # ensure train mode before ModuleValidator / DP
    if use_dp:
        local_model = ModuleValidator.fix(local_model)

    local_model = local_model.to(device)
    global_model = global_model.to(device)
    prev_model   = prev_model.to(device)

    global_model.eval()
    prev_model.eval()

    params = (list(local_model.encoder.parameters()) +
              list(local_model.classifier.parameters()))
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    if use_dp:
        pe = PrivacyEngine()
        local_model, optimizer, loader = pe.make_private(
            module=local_model, optimizer=optimizer, data_loader=loader,
            noise_multiplier=NOISE_MULTIPLIER, max_grad_norm=MAX_GRAD_NORM,
        )

    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)

            local_model.train()

            # Supervised loss
            logits   = local_model(xb)
            sup_loss = criterion(logits, yb)

            # MOON contrastive loss
            if use_dp:
                z_local = local_model._module.forward_encoder(xb)
            else:
                z_local = local_model.forward_encoder(xb)

            with torch.no_grad():
                z_global = global_model.forward_encoder(xb)
                z_prev   = prev_model.forward_encoder(xb)

            z_local_n  = F.normalize(z_local,  dim=1)
            z_global_n = F.normalize(z_global, dim=1)
            z_prev_n   = F.normalize(z_prev,   dim=1)

            # Pairwise cosine similarities scaled by temperature
            sim_pos = (z_local_n * z_global_n).sum(dim=1, keepdim=True) / MOON_TEMPERATURE
            sim_neg = (z_local_n * z_prev_n).sum(dim=1, keepdim=True)   / MOON_TEMPERATURE

            # Contrastive loss: positive = global (index 0)
            logits_con  = torch.cat([sim_pos, sim_neg], dim=1)  # (N, 2)
            labels_con  = torch.zeros(xb.size(0), dtype=torch.long, device=device)
            con_loss    = F.cross_entropy(logits_con, labels_con)

            loss = sup_loss + MOON_MU * con_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if use_dp and accountant is not None and sample_rate is not None:
                step_client_accountant(
                    accountant,
                    noise_multiplier=NOISE_MULTIPLIER,
                    sample_rate=sample_rate,
                )

    state = copy.deepcopy(
        local_model._module.state_dict() if use_dp else local_model.state_dict()
    )
    return state


# =========================
# FEDERATED MOON LOOP
# =========================
def run_moon_federated(dataset_name, seed, use_dp, data_dir, fed_dir,
                       num_clients, input_dim, device):
    """Run one MOON experiment for a given dataset, seed, and DP flag."""
    set_seed(seed)

    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    global_model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    # Previous local model states per client (initialised to global)
    prev_states = {
        cid: copy.deepcopy(global_model.state_dict())
        for cid in range(num_clients)
    }

    all_clients = list(range(num_clients))

    # Persistent per-client DP accountants (only when use_dp=True).
    # Stepped on every private gradient step across ALL rounds so
    # composition is correct.
    client_accountants = {}
    client_sample_rates = {}
    if use_dp:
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
        updated_prev = {}

        for cid in selected:
            X_c = np.load(os.path.join(fed_dir, f"X_client_{cid}.npy"))
            y_c = np.load(os.path.join(fed_dir, f"y_client_{cid}.npy"))

            if use_dp and len(np.unique(y_c)) < 2:
                continue

            local_model = copy.deepcopy(global_model).to(device)
            prev_model  = copy.deepcopy(global_model)
            prev_model.load_state_dict(prev_states[cid])
            prev_model = prev_model.to(device)

            state = train_moon_local(
                local_model, global_model, prev_model,
                X_c, y_c, device, use_dp=use_dp,
                accountant=client_accountants.get(cid) if use_dp else None,
                sample_rate=client_sample_rates.get(cid) if use_dp else None,
            )

            local_weights.append(state)
            local_sizes.append(len(y_c))

            # Save this round's local state as the new "previous"
            updated_prev[cid] = state

        if not local_weights:
            continue

        # Update previous states for participating clients
        prev_states.update(updated_prev)

        new_w = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_w)

        metrics      = evaluate(global_model, X_test, y_test, device)
        last_metrics = metrics
        last_round   = rnd

    # Final-round release — best-F1 selection is data-dependent and
    # NOT covered by the DP-SGD analysis.
    if last_metrics is None:
        return None

    method_name = "moon_dp" if use_dp else "moon"
    results = {
        "seed":           seed,
        "released_round": last_round,
        "dataset":        dataset_name,
        "method":         method_name,
        **last_metrics,
    }
    if use_dp:
        final_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
        results.update(final_eps)
        results["epsilon"]          = final_eps.get("epsilon_worst")
        results["noise_multiplier"] = NOISE_MULTIPLIER
        results["max_grad_norm"]    = MAX_GRAD_NORM
    return results


# =========================
# AGGREGATION HELPERS
# =========================
def load_seed_results(base, dataset, method, seeds):
    """Load results.json for every available seed. Returns list of dicts."""
    runs = []
    for seed in seeds:
        path = os.path.join(base, dataset, method, f"seed_{seed}", "results.json")
        if os.path.exists(path):
            with open(path) as f:
                runs.append(json.load(f))
        else:
            print(f"  [WARN] missing: {path}")
    return runs


def compute_stats(runs, metric):
    vals = [r[metric] for r in runs if r.get(metric) is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def fmt_mean_std(mean, std, decimals=4):
    if mean is None:
        return "--"
    s = f"{{:.{decimals}f}}"
    return f"{s.format(mean)} $\\pm$ {s.format(std)}"


def fmt_eps(runs):
    vals = [r["epsilon"] for r in runs if "epsilon" in r]
    if not vals:
        return "--"
    return f"{np.mean(vals):.2f} $\\pm$ {np.std(vals):.2f}"


def build_moon_summary(dataset, seeds):
    """
    Return per-method mean±std dict for all 6 methods.
    MOON/MOON+DP: loaded from outputs_moon/
    Others: loaded from outputs_multiseed/
    """
    method_sources = {
        "fedavg":       (MULTISEED_BASE, "fedavg"),
        "fedavg_dp":    (MULTISEED_BASE, "fedavg_dp"),
        "fed_cssl":     (MULTISEED_BASE, "fed_cssl"),
        "moon":         (BASE_OUT,       "moon"),
        "moon_dp":      (BASE_OUT,       "moon_dp"),
        "fed_cssl_dp":  (MULTISEED_BASE, "fed_cssl_dp"),
    }

    summary = {}
    for label, (base, method) in method_sources.items():
        runs = load_seed_results(base, dataset, method, seeds)
        entry = {"n_seeds": len(runs)}
        for metric in ["accuracy", "precision", "recall", "f1", "auc", "fpr"]:
            mean, std = compute_stats(runs, metric)
            entry[metric] = {"mean": mean, "std": std}
        eps_vals = [r["epsilon"] for r in runs if "epsilon" in r]
        if eps_vals:
            entry["epsilon"] = {
                "mean": float(np.mean(eps_vals)),
                "std":  float(np.std(eps_vals)),
            }
        summary[label] = entry
    return summary


# =========================
# TABLE GENERATION
# =========================
def build_comparison_table(dataset, summary):
    """
    Build a LaTeX table comparing all 6 methods with mean±std over 5 seeds.
    Includes: FedAvg, FedAvg+DP, MOON, MOON+DP, Fed-CSSL, Fed-CSSL-DP.
    """
    ds_label = "Bot-IoT" if dataset == "botiot" else "TON-IoT"

    METHOD_ORDER = ["fedavg", "fedavg_dp", "moon", "moon_dp", "fed_cssl", "fed_cssl_dp"]
    METHOD_LABELS = {
        "fedavg":       "FedAvg",
        "fedavg_dp":    "FedAvg+DP",
        "moon":         "MOON",
        "moon_dp":      "MOON+DP",
        "fed_cssl":     "Fed-CSSL",
        "fed_cssl_dp":  "\\textbf{Fed-CSSL-DP}",
    }
    PRIVATE_METHODS = {"fedavg_dp", "moon_dp", "fed_cssl_dp"}

    # Identify best private F1 (mean) for highlighting
    best_private_f1 = -1.0
    best_private_method = None
    for m in PRIVATE_METHODS:
        entry = summary.get(m, {})
        mean_f1 = entry.get("f1", {}).get("mean")
        if mean_f1 is not None and mean_f1 > best_private_f1:
            best_private_f1 = mean_f1
            best_private_method = m

    n_seeds = next(
        (summary[m]["n_seeds"] for m in METHOD_ORDER if m in summary), 5
    )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (f"\\caption{{Comparison with MOON baseline on {ds_label} "
         f"(mean $\\pm$ std over {n_seeds} seeds). "
         r"$\varepsilon_{\mathrm{worst}}$\,=\,-- for non-private methods; "
         r"otherwise it is the cumulative worst-case per-client privacy loss at "
         r"the released (final) round, $\delta{=}10^{-5}$, RDP accountant. "
         r"Best private F1 in \textbf{bold}.}"),
        f"\\label{{tab:moon_{dataset}}}",
        r"\begin{tabular}{lcccccc@{\hspace{4pt}}c}",
        r"\hline",
        (r"\textbf{Method} & \textbf{Accuracy} & \textbf{Precision} "
         r"& \textbf{Recall} & \textbf{F1-score} "
         r"& \textbf{AUC} & \textbf{FPR} & $\boldsymbol{\varepsilon_{\mathrm{worst}}}$ \\"),
        r"\hline",
    ]

    for m in METHOD_ORDER:
        entry = summary.get(m)
        if not entry or entry["n_seeds"] == 0:
            continue

        cells = []
        for metric in ["accuracy", "precision", "recall", "f1", "auc", "fpr"]:
            mean = entry.get(metric, {}).get("mean")
            std  = entry.get(metric, {}).get("std")
            cell = fmt_mean_std(mean, std)
            # Bold best private F1
            if metric == "f1" and m == best_private_method and mean is not None:
                cell = f"\\textbf{{{cell}}}"
            cells.append(cell)

        eps_cell = "--"
        if "epsilon" in entry:
            eps_mean = entry["epsilon"].get("mean")
            eps_std  = entry["epsilon"].get("std")
            if eps_mean is not None:
                eps_cell = f"{eps_mean:.2f} $\\pm$ {eps_std:.2f}"

        label = METHOD_LABELS[m]
        lines.append(f"{label} & " + " & ".join(cells) + f" & {eps_cell} \\\\")

    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def print_summary_table(dataset, summary):
    METHOD_ORDER = ["fedavg", "fedavg_dp", "moon", "moon_dp", "fed_cssl", "fed_cssl_dp"]
    print(f"\n{'='*90}")
    print(f"  {dataset.upper()} — MOON Comparison (mean ± std, n seeds)")
    print(f"{'='*90}")
    print(f"{'Method':<16} {'F1':>14} {'AUC':>14} {'FPR':>14} {'ε':>14}  seeds")
    print("-" * 80)
    for m in METHOD_ORDER:
        entry = summary.get(m, {})
        n = entry.get("n_seeds", 0)
        f1_m  = entry.get("f1",  {}).get("mean")
        f1_s  = entry.get("f1",  {}).get("std", 0)
        auc_m = entry.get("auc", {}).get("mean")
        auc_s = entry.get("auc", {}).get("std", 0)
        fpr_m = entry.get("fpr", {}).get("mean")
        fpr_s = entry.get("fpr", {}).get("std", 0)

        f1_str  = f"{f1_m:.4f}±{f1_s:.4f}"  if f1_m  is not None else "N/A"
        auc_str = f"{auc_m:.4f}±{auc_s:.4f}" if auc_m is not None else "N/A"
        fpr_str = f"{fpr_m:.4f}±{fpr_s:.4f}" if fpr_m is not None else "N/A"

        eps_entry = entry.get("epsilon", {})
        eps_mean  = eps_entry.get("mean")
        eps_std   = eps_entry.get("std", 0)
        eps_str   = f"{eps_mean:.2f}±{eps_std:.2f}" if eps_mean is not None else "  --"

        print(f"{m:<16} {f1_str:>14} {auc_str:>14} {fpr_str:>14} {eps_str:>14}  n={n}")


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["botiot", "toniot", "edgeiiot", "both"],
                        default="both")
    parser.add_argument("--seeds", type=str,
                        default=",".join(str(s) for s in SEEDS))
    args = parser.parse_args()

    seeds    = [int(s) for s in args.seeds.split(",")]
    datasets = ["botiot", "toniot"] if args.dataset == "both" else [args.dataset]
    device   = get_device()
    os.makedirs(BASE_OUT, exist_ok=True)

    print(f"Device: {device}")
    print(f"Seeds:  {seeds}")

    # ---- Training loop ----
    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]

        for method in METHODS:
            use_dp = "dp" in method

            for seed in seeds:
                out_dir  = os.path.join(BASE_OUT, ds, method, f"seed_{seed}")
                result_f = os.path.join(out_dir, "results.json")

                if os.path.exists(result_f):
                    print(f"[SKIP] {ds}/{method}/seed_{seed} — already exists")
                    continue

                os.makedirs(out_dir, exist_ok=True)
                print(f"\n{'='*60}")
                print(f" {ds.upper()} | {method} | seed={seed}")
                print(f"{'='*60}")

                results = run_moon_federated(
                    dataset_name=ds,
                    seed=seed,
                    use_dp=use_dp,
                    data_dir=cfg["data_dir"],
                    fed_dir=cfg["fed_dir"],
                    num_clients=cfg["num_clients"],
                    input_dim=cfg["input_dim"],
                    device=device,
                )

                if results:
                    with open(result_f, "w") as f:
                        json.dump(results, f, indent=2)
                    eps_str = f"{results['epsilon']:.4f}" if "epsilon" in results else "--"
                    print(f"  -> F1={results['f1']:.4f}  ε={eps_str}")

    # ---- Aggregation and table generation ----
    for ds in datasets:
        summary = build_moon_summary(ds, seeds)

        # Print to console
        print_summary_table(ds, summary)

        # Save JSON summary
        with open(os.path.join(BASE_OUT, f"summary_{ds}.json"), "w") as f:
            json.dump(summary, f, indent=2)

        # Save LaTeX table
        latex    = build_comparison_table(ds, summary)
        tex_path = os.path.join(BASE_OUT, f"latex_table_moon_{ds}.tex")
        with open(tex_path, "w") as f:
            f.write(latex)
        print(f"\nLaTeX table saved: {tex_path}")

    print("\nAll MOON results saved.")


if __name__ == "__main__":
    main()
