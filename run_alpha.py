"""E3 (exploratory): sensitivity to client heterogeneity.

Edge-IIoTset, random 5% public pool, public-only preprocessing, ε = 3 (σ re-calibrated per run),
Dirichlet α ∈ {0.1, 1.0}; α = 0.5 is taken from the corrected re-run R1.
See reports/PLAN_2026-10-27_audit_corrections.md (E3).

    python run_alpha.py --workers 16
Output: outputs_alpha/edgeiiot_a<alpha>/<method>/seed_<s>.json
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

ALPHAS = [0.1, 1.0]
SEEDS = range(200, 210)
METHODS = ["scratch_eps3", "pub_sup_eps3", "public_only"]


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import evaluate, run_federated
    from src.model import FedCSSLModel
    alpha, method, seed, out = job
    t0 = time.time()
    clients, public, test = build_public_private("edgeiiot", seed, public_frac=0.05, mode="random",
                                                 alpha=alpha, preprocess="public")
    init = pretrain_public(public, "sup", seed) if method in ("pub_sup_eps3", "public_only") else None
    if method == "public_only":
        model = FedCSSLModel(public[0].shape[1], 128, 64, 32, 2)
        model.load_state_dict(init)
        res = {"method": "public_only", "seed": seed, **evaluate(model, *test)}
    else:
        res = run_federated("fedavg_dp", clients, test, seed, init_state=init, target_eps=3.0)
    res.update(dataset="edgeiiot", alpha=alpha, alpha_method=method, runtime_s=time.time() - t0,
               client_sizes=[int(len(c["y_l"])) for c in clients],
               client_attack_frac=[float(np.mean(c["y_l"])) for c in clients])
    res.pop("_scores", None)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    eps = f" eps={res['epsilon_worst']:.2f} sigma={res['sigma']:.2f}" if "epsilon_worst" in res else ""
    return f"{out}: auc={res['auc']:.4f}{eps}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    todo = [(a, m, s, f"outputs_alpha/edgeiiot_a{a:g}/{m}/seed_{s}.json")
            for a in ALPHAS for m in METHODS for s in SEEDS]
    todo = [j for j in todo if not os.path.exists(j[3])]
    print(len(todo), "jobs", flush=True)
    with Pool(args.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
