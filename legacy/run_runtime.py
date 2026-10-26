"""
Runtime measurement for Fed-CSSL-DP paper.

Measures mean wall-clock time per communication round for:
    - FedAvg+DP
    - Fed-CSSL-DP

Uses a single seed (42) and 10 timed rounds (after a 2-round warm-up)
on both Bot-IoT and TON-IoT.

Outputs:
    outputs_runtime/runtime_results.json
    outputs_runtime/latex_table_runtime.tex

Usage:
    python run_runtime.py [--dataset botiot|toniot|both] [--rounds 10]
"""

import os, json, copy, random, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

from src.model import FedCSSLModel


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
}

SEED            = 42
WARMUP_ROUNDS   = 2    # discarded
TIMED_ROUNDS    = 10   # averaged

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

BASE_OUT = "outputs_runtime"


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
def train_supervised_dp(model, X, y, device):
    loader = make_loader(X, y, shuffle=True)
    model  = ModuleValidator.fix(model).to(device)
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
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    state = copy.deepcopy(model._module.state_dict())
    return state


def train_cssl_then_dp(model, X, y, device):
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

    state = train_supervised_dp(model, X, y, device)
    return state


# =========================
# TIMED ROUND
# =========================
def run_one_round(global_model, fed_dir, num_clients, device, use_cssl):
    """Run one full federated round and return wall-clock time in seconds."""
    all_clients = list(range(num_clients))
    m = max(1, int(CLIENT_FRACTION * num_clients))
    selected = random.sample(all_clients, m)

    local_weights, local_sizes = [], []

    t0 = time.perf_counter()
    for cid in selected:
        X_c = np.load(os.path.join(fed_dir, f"X_client_{cid}.npy"))
        y_c = np.load(os.path.join(fed_dir, f"y_client_{cid}.npy"))

        if len(np.unique(y_c)) < 2:
            continue

        local_model = copy.deepcopy(global_model).to(device)

        if use_cssl:
            state = train_cssl_then_dp(local_model, X_c, y_c, device)
        else:
            state = train_supervised_dp(local_model, X_c, y_c, device)

        local_weights.append(state)
        local_sizes.append(len(y_c))

    if local_weights:
        new_w = average_weights(local_weights, local_sizes)
        global_model.load_state_dict(new_w)

    elapsed = time.perf_counter() - t0
    return global_model, elapsed


def measure_runtime(dataset_name, use_cssl, data_dir, fed_dir,
                    num_clients, input_dim, device,
                    warmup=WARMUP_ROUNDS, timed=TIMED_ROUNDS):
    set_seed(SEED)

    global_model = FedCSSLModel(
        input_dim=input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM,
        proj_dim=PROJ_DIM, num_classes=NUM_CLASSES,
    ).to(device)

    # Warm-up (not timed)
    for _ in range(warmup):
        global_model, _ = run_one_round(
            global_model, fed_dir, num_clients, device, use_cssl
        )

    # Timed rounds
    times = []
    for _ in range(timed):
        global_model, t = run_one_round(
            global_model, fed_dir, num_clients, device, use_cssl
        )
        times.append(t)

    return {
        "dataset": dataset_name,
        "method": "fed_cssl_dp" if use_cssl else "fedavg_dp",
        "warmup_rounds": warmup,
        "timed_rounds": timed,
        "mean_round_time_s": float(np.mean(times)),
        "std_round_time_s":  float(np.std(times)),
        "min_round_time_s":  float(np.min(times)),
        "max_round_time_s":  float(np.max(times)),
        "device": str(device),
    }


# =========================
# LATEX TABLE
# =========================
def build_latex_table(all_results):
    """
    Build a table comparing FedAvg+DP vs Fed-CSSL-DP wall-clock time per round
    on both datasets.
    """
    caption = (
        "Mean wall-clock time per communication round (seconds). "
        "Measured over 10 rounds (2-round warm-up discarded) on a single machine. "
        "Values are mean $\\pm$ std over timed rounds. "
        "Fed-CSSL-DP adds one CSSL pretraining epoch per round; "
        "communication overhead and inference complexity are unchanged."
    )
    label = "tab:runtime"

    method_display = {
        "fedavg_dp":   "FedAvg+DP",
        "fed_cssl_dp": "Fed-CSSL-DP",
    }
    ds_display = {
        "botiot": "Bot-IoT",
        "toniot": "TON-IoT",
    }

    # Organise results: results_map[dataset][method] = entry
    results_map = {}
    for r in all_results:
        ds = r["dataset"]
        m  = r["method"]
        results_map.setdefault(ds, {})[m] = r

    rows = []
    for ds in ["botiot", "toniot"]:
        for method in ["fedavg_dp", "fed_cssl_dp"]:
            r = results_map.get(ds, {}).get(method, {})
            mean_t = r.get("mean_round_time_s")
            std_t  = r.get("std_round_time_s")
            device = r.get("device", "--")
            t_str = f"{mean_t:.1f} $\\pm$ {std_t:.1f}" if mean_t is not None else "--"
            rows.append(
                f"{ds_display.get(ds, ds)} & {method_display.get(method, method)} "
                f"& {t_str} & {device} \\\\"
            )

    tex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\begin{tabular}{llcc}\n"
        "\\hline\n"
        "\\textbf{Dataset} & \\textbf{Method} & "
        "\\textbf{Time / round (s)} & \\textbf{Device} \\\\\n"
        "\\hline\n"
        + "\n".join(rows) + "\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    return tex


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["botiot", "toniot", "both"],
                        default="both")
    parser.add_argument("--rounds", type=int, default=TIMED_ROUNDS,
                        help="Number of timed rounds per method")
    args = parser.parse_args()

    datasets = ["botiot", "toniot"] if args.dataset == "both" else [args.dataset]
    device   = get_device()
    print(f"Device: {device}  |  warmup={WARMUP_ROUNDS}  |  timed={args.rounds}")

    os.makedirs(BASE_OUT, exist_ok=True)
    all_results = []

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        for use_cssl in [False, True]:
            method = "fed_cssl_dp" if use_cssl else "fedavg_dp"
            print(f"\nTiming {ds}/{method} ...")
            result = measure_runtime(
                dataset_name=ds, use_cssl=use_cssl,
                data_dir=cfg["data_dir"], fed_dir=cfg["fed_dir"],
                num_clients=cfg["num_clients"], input_dim=cfg["input_dim"],
                device=device, warmup=WARMUP_ROUNDS, timed=args.rounds,
            )
            all_results.append(result)
            print(f"  {method} on {ds}: "
                  f"{result['mean_round_time_s']:.2f} ± {result['std_round_time_s']:.2f} s/round")

    # Save JSON
    out_path = os.path.join(BASE_OUT, "runtime_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {out_path}")

    # Save LaTeX table
    tex = build_latex_table(all_results)
    tex_path = os.path.join(BASE_OUT, "latex_table_runtime.tex")
    with open(tex_path, "w") as f:
        f.write(tex)
    print(f"Saved {tex_path}")

    # Print table
    print("\nRuntime summary:")
    print(f"  {'Dataset':8s}  {'Method':15s}  {'Mean (s)':10s}  {'Std (s)':8s}")
    for r in all_results:
        print(f"  {r['dataset']:8s}  {r['method']:15s}  "
              f"{r['mean_round_time_s']:10.2f}  {r['std_round_time_s']:8.2f}")


if __name__ == "__main__":
    main()
