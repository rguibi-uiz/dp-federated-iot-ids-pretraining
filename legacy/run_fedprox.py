"""
FedProx and FedProx+DP baseline for Fed-CSSL-DP paper.

FedProx adds a proximal regularization term to each client's local loss:
    L_total = L_CE(f(x), y) + (mu/2) * ||w_local - w_global||^2

For FedProx+DP: DP-SGD privatizes the CE gradient; the proximal correction
is then applied as a deterministic parameter update after the DP step so that
Opacus per-sample accounting remains correct (proximal gradient is not
per-sample dependent).

Outputs (per seed):
    outputs_fedprox/{dataset}/{method}/seed_{seed}/results.json

Aggregated (mean +- std over 5 seeds):
    outputs_fedprox/summary_{dataset}.json
    outputs_fedprox/latex_table_fedprox_{dataset}.tex

Usage:
    python run_fedprox.py [--dataset botiot|toniot|both]
"""

import os, json, copy, random, time, argparse
import numpy as np
import torch
import torch.nn as nn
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
METHODS         = ["fedprox", "fedprox_dp"]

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

FEDPROX_MU       = 0.01    # proximal coefficient
MAX_GRAD_NORM    = 1.0
NOISE_MULTIPLIER = 1.0
DELTA            = 1e-5

BASE_OUT = "outputs_fedprox"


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
        "accuracy":  float(acc),  "precision": float(prec),
        "recall":    float(rec),  "f1":        float(f1),
        "auc":       auc,         "fpr":       float(fpr),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def make_loader(X, y, shuffle=True):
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
# FEDPROX LOCAL TRAINING
# =========================
def train_fedprox_local(local_model, global_state, X, y, device, use_dp,
                        accountant=None, sample_rate=None):
    """
    FedProx local step.

    Without DP:
        Loss = CE(logits, y) + (mu/2) * ||w_local - w_global||^2
        Optimized end-to-end with Adam.

    With DP:
        Step 1 — DP-SGD on CE loss only (per-sample clipping via Opacus).
                 The persistent per-client accountant is stepped after
                 every optimizer.step() so composition across rounds is
                 correct.
        Step 2 — Proximal correction applied directly to parameters
                 (deterministic; not per-sample → no impact on DP accounting).
    """
    loader  = make_loader(X, y, shuffle=True)
    criterion = nn.CrossEntropyLoss()

    if use_dp:
        local_model = ModuleValidator.fix(local_model)
        local_model = local_model.to(device)
        local_model.train()

        params = (list(local_model.encoder.parameters()) +
                  list(local_model.classifier.parameters()))
        optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)

        pe = PrivacyEngine()
        local_model, optimizer, loader = pe.make_private(
            module=local_model, optimizer=optimizer, data_loader=loader,
            noise_multiplier=NOISE_MULTIPLIER, max_grad_norm=MAX_GRAD_NORM,
        )

        for _ in range(LOCAL_EPOCHS):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                local_model.train()
                optimizer.zero_grad()
                logits = local_model(xb)
                loss = criterion(logits, yb)   # CE only — Opacus handles per-sample clip
                loss.backward()
                optimizer.step()
                if accountant is not None and sample_rate is not None:
                    step_client_accountant(
                        accountant,
                        noise_multiplier=NOISE_MULTIPLIER,
                        sample_rate=sample_rate,
                    )

        # Proximal correction: w <- w - lr * mu * (w - w_global)
        # Applied after DP-SGD; gradient is uniform across samples → no privacy cost
        inner = local_model._module
        with torch.no_grad():
            for name, param in inner.named_parameters():
                if name in global_state:
                    g_param = global_state[name].to(device)
                    param.data -= LR * FEDPROX_MU * (param.data - g_param)

        state = copy.deepcopy(inner.state_dict())

    else:
        local_model = local_model.to(device)
        local_model.train()
        params = (list(local_model.encoder.parameters()) +
                  list(local_model.classifier.parameters()))
        optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)

        for _ in range(LOCAL_EPOCHS):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                local_model.train()
                optimizer.zero_grad()
                logits = local_model(xb)
                ce_loss = criterion(logits, yb)

                # Proximal term: (mu/2) * sum ||w_local - w_global||^2
                prox = torch.tensor(0.0, device=device)
                for name, param in local_model.named_parameters():
                    if name in global_state:
                        g = global_state[name].to(device)
                        prox = prox + ((param - g) ** 2).sum()
                loss = ce_loss + (FEDPROX_MU / 2.0) * prox

                loss.backward()
                optimizer.step()

        state = copy.deepcopy(local_model.state_dict())

    return state


# =========================
# FEDERATED LOOP
# =========================
def run_fedprox(dataset_name, seed, use_dp, data_dir, fed_dir,
                num_clients, input_dim, device):
    set_seed(seed)

    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    global_model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    all_clients = list(range(num_clients))
    round_times = []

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
        t0 = time.time()
        m = max(1, int(CLIENT_FRACTION * num_clients))
        selected = random.sample(all_clients, m)

        local_weights, local_sizes = [], []
        global_state = copy.deepcopy(global_model.state_dict())

        for cid in selected:
            X_c = np.load(os.path.join(fed_dir, f"X_client_{cid}.npy"))
            y_c = np.load(os.path.join(fed_dir, f"y_client_{cid}.npy"))

            if use_dp and len(np.unique(y_c)) < 2:
                continue

            local_model = copy.deepcopy(global_model).to(device)
            state = train_fedprox_local(
                local_model, global_state, X_c, y_c, device, use_dp=use_dp,
                accountant=client_accountants.get(cid) if use_dp else None,
                sample_rate=client_sample_rates.get(cid) if use_dp else None,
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
        round_times.append(time.time() - t0)

    # Final-round release — best-F1 selection is data-dependent and
    # NOT covered by the DP-SGD analysis.
    if last_metrics is None:
        return None

    method_name = "fedprox_dp" if use_dp else "fedprox"
    results = {
        "seed":              seed,
        "released_round":    last_round,
        "dataset":           dataset_name,
        "method":            method_name,
        **last_metrics,
        "mean_round_time_s": float(np.mean(round_times)) if round_times else None,
    }
    if use_dp:
        final_eps = summarize_client_epsilons(client_accountants, delta=DELTA)
        results.update(final_eps)
        results["epsilon"]          = final_eps.get("epsilon_worst")
        results["noise_multiplier"] = NOISE_MULTIPLIER
        results["max_grad_norm"]    = MAX_GRAD_NORM
        results["fedprox_mu"]       = FEDPROX_MU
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


def fmt_eps(runs):
    vals = [r["epsilon"] for r in runs if "epsilon" in r]
    if not vals:
        return "--"
    return f"{np.mean(vals):.2f} $\\pm$ {np.std(vals):.2f}"


def build_summary(dataset, seeds):
    """
    Load all seed results for fedprox and fedprox_dp.
    Also load FedAvg+DP and Fed-CSSL-DP from outputs_multiseed for comparison.
    """
    sources = {
        "fedavg_dp":   ("outputs_multiseed", "fedavg_dp"),
        "fedprox":     (BASE_OUT,             "fedprox"),
        "fedprox_dp":  (BASE_OUT,             "fedprox_dp"),
        "fed_cssl_dp": ("outputs_multiseed",  "fed_cssl_dp"),
    }
    summary = {}
    for label, (base, method) in sources.items():
        runs = []
        for seed in seeds:
            path = os.path.join(base, dataset, method, f"seed_{seed}", "results.json")
            if os.path.exists(path):
                with open(path) as f:
                    runs.append(json.load(f))
            else:
                print(f"  [WARN] missing {path}")
        entry = {"n_seeds": len(runs)}
        for metric in ["accuracy", "precision", "recall", "f1", "auc", "fpr"]:
            m, s = compute_stats(runs, metric)
            entry[metric] = {"mean": m, "std": s}
        eps_vals = [r["epsilon"] for r in runs if "epsilon" in r]
        if eps_vals:
            entry["epsilon"] = {
                "mean": float(np.mean(eps_vals)),
                "std":  float(np.std(eps_vals)),
            }
        rt_vals = [r["mean_round_time_s"] for r in runs if "mean_round_time_s" in r]
        if rt_vals:
            entry["mean_round_time_s"] = {
                "mean": float(np.mean(rt_vals)),
                "std":  float(np.std(rt_vals)),
            }
        summary[label] = entry
    return summary


def build_latex_table(summary, dataset):
    method_labels = {
        "fedavg_dp":   "FedAvg+DP",
        "fedprox":     "FedProx",
        "fedprox_dp":  "FedProx+DP",
        "fed_cssl_dp": "\\textbf{Fed-CSSL-DP}",
    }
    caption = (
        f"Comparison with FedProx baseline on {dataset.replace('toniot','TON-IoT').replace('botiot','Bot-IoT')}"
        f" (mean $\\pm$ std over 5 seeds). "
        f"$\\varepsilon_{{\\mathrm{{worst}}}}$\\,=\\,-- for non-private methods; "
        f"otherwise it is the cumulative worst-case per-client privacy loss at "
        f"the released (final) round, $\\delta{{=}}10^{{-5}}$, RDP accountant. "
        f"Best private F1 in \\textbf{{bold}}."
    )
    label = f"tab:fedprox_{dataset}"

    rows = []
    best_f1 = max(
        (summary[k]["f1"]["mean"] or 0)
        for k in ["fedavg_dp", "fedprox_dp", "fed_cssl_dp"]
    )

    for key, display in method_labels.items():
        e = summary.get(key, {})
        f1_mean = e.get("f1", {}).get("mean")
        f1_std  = e.get("f1", {}).get("std")
        f1_str  = fmt(f1_mean, f1_std)
        if f1_mean is not None and abs(f1_mean - best_f1) < 1e-5 and key != "fedprox":
            f1_str = f"\\textbf{{{f1_str}}}"

        eps_e = e.get("epsilon", {})
        if eps_e and eps_e.get("mean") is not None:
            eps_str = f"{eps_e['mean']:.2f} $\\pm$ {eps_e['std']:.2f}"
        else:
            eps_str = "--"
        row = " & ".join([
            display,
            fmt(e.get("accuracy", {}).get("mean"), e.get("accuracy", {}).get("std")),
            fmt(e.get("precision", {}).get("mean"), e.get("precision", {}).get("std")),
            fmt(e.get("recall", {}).get("mean"), e.get("recall", {}).get("std")),
            f1_str,
            fmt(e.get("auc", {}).get("mean"), e.get("auc", {}).get("std")),
            fmt(e.get("fpr", {}).get("mean"), e.get("fpr", {}).get("std")),
            eps_str,
        ])
        rows.append(row + " \\\\")

    tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\begin{tabular}{lcccccc@{\\hspace{4pt}}c}\n"
        "\\hline\n"
        "\\textbf{Method} & \\textbf{Accuracy} & \\textbf{Precision} & "
        "\\textbf{Recall} & \\textbf{F1-score} & \\textbf{AUC} & \\textbf{FPR} "
        "& $\\boldsymbol{\\varepsilon_{\\mathrm{worst}}}$ \\\\\n"
        "\\hline\n"
        + "\n".join(rows) + "\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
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
    print(f"Device: {device}  |  mu={FEDPROX_MU}  |  sigma={NOISE_MULTIPLIER}  |  C={MAX_GRAD_NORM}")

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        for method in METHODS:
            use_dp = method.endswith("_dp")
            for seed in SEEDS:
                out_dir = os.path.join(BASE_OUT, ds, method, f"seed_{seed}")
                result_path = os.path.join(out_dir, "results.json")
                if os.path.exists(result_path):
                    print(f"  [SKIP] {ds}/{method}/seed_{seed}")
                    continue

                print(f"  Running {ds}/{method}/seed_{seed} ...")
                results = run_fedprox(
                    dataset_name=ds, seed=seed, use_dp=use_dp,
                    data_dir=cfg["data_dir"], fed_dir=cfg["fed_dir"],
                    num_clients=cfg["num_clients"], input_dim=cfg["input_dim"],
                    device=device,
                )
                os.makedirs(out_dir, exist_ok=True)
                with open(result_path, "w") as f:
                    json.dump(results, f, indent=2)
                print(f"    F1={results['f1']:.4f}  eps={results.get('epsilon','--')}  "
                      f"t/round={results['mean_round_time_s']:.1f}s")

        # Aggregate
        print(f"\nAggregating {ds} ...")
        summary = build_summary(ds, SEEDS)
        summary_path = os.path.join(BASE_OUT, f"summary_{ds}.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved {summary_path}")

        tex = build_latex_table(summary, ds)
        tex_path = os.path.join(BASE_OUT, f"latex_table_fedprox_{ds}.tex")
        with open(tex_path, "w") as f:
            f.write(tex)
        print(f"  Saved {tex_path}")

        # Print summary
        for key in ["fedavg_dp", "fedprox", "fedprox_dp", "fed_cssl_dp"]:
            e = summary.get(key, {})
            f1 = e.get("f1", {})
            eps = e.get("epsilon", {})
            print(f"  {key:15s}  F1={f1.get('mean',0):.4f}±{f1.get('std',0):.4f}  "
                  f"eps={eps.get('mean','--')}")


if __name__ == "__main__":
    main()
