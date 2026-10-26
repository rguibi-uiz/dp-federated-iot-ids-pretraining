"""
Run the four main methods on Edge-IIoTset for a single seed, logging per-round
test F1 so the convergence figure (fig_edgeiiot_f1_rounds) can be produced.

The main multi-seed runner (run_multiseed.py) stores only final metrics, so the
per-round history needed for the Bot-IoT / TON-IoT convergence plots was never
saved for Edge-IIoT. This script reuses run_multiseed's federated engine helpers
and records F1 after every communication round.

Output: outputs_history_edgeiiot/{method}/history.json  with {round:[...], test_f1:[...]}
"""
import os, json, copy, random
import numpy as np
import torch

import run_multiseed as rm

SEED = 42
METHODS = ["fedavg", "fed_cssl", "fedavg_dp", "fed_cssl_dp"]
DS = "edgeiiot"
OUT = "outputs_history_edgeiiot"


def run_with_history(method, cfg, device):
    rm.set_seed(SEED)
    X_test, y_test = rm.load_test_data(cfg["data_dir"])
    num_clients = cfg["num_clients"]
    input_dim = cfg["input_dim"]

    global_model = rm.FedCSSLModel(
        input_dim=input_dim, hidden_dim=rm.HIDDEN_DIM, latent_dim=rm.LATENT_DIM,
        proj_dim=rm.PROJ_DIM, num_classes=rm.NUM_CLASSES,
    ).to(device)

    all_clients = list(range(num_clients))
    use_cssl = "cssl" in method
    use_dp = "dp" in method

    # persistent per-client accountants (kept for parity with the main runner;
    # epsilon is not needed for the convergence curve)
    from opacus.accountants import RDPAccountant
    client_accountants, client_sample_rates = {}, {}
    if use_dp:
        for cid in all_clients:
            _, y_c = rm.load_client_data(cid, cfg["fed_dir"])
            if len(y_c) == 0:
                continue
            client_accountants[cid] = RDPAccountant()
            client_sample_rates[cid] = rm.BATCH_SIZE / len(y_c)

    rounds, f1_hist = [], []
    for rnd in range(1, rm.ROUNDS + 1):
        m = max(1, int(rm.CLIENT_FRACTION * num_clients))
        selected = random.sample(all_clients, m)
        local_weights, local_sizes = [], []
        for cid in selected:
            X_c, y_c = rm.load_client_data(cid, cfg["fed_dir"])
            if len(np.unique(y_c)) < 2:
                continue
            local_model = copy.deepcopy(global_model).to(device)
            acc_c = client_accountants.get(cid) if use_dp else None
            srat_c = client_sample_rates.get(cid) if use_dp else None
            if use_cssl:
                state = rm.train_cssl_then_supervised(
                    local_model, X_c, y_c, device, use_dp=use_dp,
                    accountant=acc_c, sample_rate=srat_c)
            else:
                state = rm.train_supervised(
                    local_model, X_c, y_c, device, use_dp=use_dp,
                    accountant=acc_c, sample_rate=srat_c)
            local_weights.append(state)
            local_sizes.append(len(y_c))
        if not local_weights:
            continue
        global_model.load_state_dict(rm.average_weights(local_weights, local_sizes))
        metrics = rm.evaluate(global_model, X_test, y_test, device)
        rounds.append(rnd)
        f1_hist.append(metrics["f1"])
        print(f"  {method} round {rnd}: F1={metrics['f1']:.4f}", flush=True)

    return {"round": rounds, "test_f1": f1_hist}


def main():
    device = rm.get_device()
    cfg = rm.DATASET_CONFIGS[DS]
    print(f"Device: {device}  |  logging per-round history for {DS}")
    for method in METHODS:
        out_dir = os.path.join(OUT, method)
        os.makedirs(out_dir, exist_ok=True)
        rf = os.path.join(out_dir, "history.json")
        if os.path.exists(rf):
            print(f"[SKIP] {method} (history exists)")
            continue
        print(f"\n===== {DS} | {method} =====")
        hist = run_with_history(method, cfg, device)
        with open(rf, "w") as f:
            json.dump(hist, f, indent=2)
        print(f"  -> saved {rf} (final F1={hist['test_f1'][-1]:.4f})")
    print("\nDone. Per-round histories saved under", OUT)


if __name__ == "__main__":
    main()
