"""Pilot: public pretraining + private federated DP fine-tuning.
See reports/PREDECLARED_public_pilot.md.

    python run_public_pilot.py --workers 16
Output: outputs_public/<dataset>/<method>_eps<target>/seed_<s>.json
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import torch

DATASETS = ["edgeiiot", "toniot"]
SEEDS = range(5)
TARGETS = [3.0, 8.0]
DP_METHODS = ["scratch", "pub_cssl", "pub_sup"]


def jobs():
    for ds in DATASETS:
        for seed in SEEDS:
            specs = [(m, t) for m in DP_METHODS for t in TARGETS] + [("fedavg", None)]
            for method, target in specs:
                name = method if target is None else f"{method}_eps{target:g}"
                out = f"outputs_public/{ds}/{name}/seed_{seed}.json"
                if not os.path.exists(out):
                    yield dict(dataset=ds, seed=seed, method=method, target=target, out=out)


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import run_federated

    t0 = time.time()
    clients, public, test = build_public_private(job["dataset"], job["seed"])
    init = None
    if job["method"].startswith("pub_"):
        init = pretrain_public(public, job["method"][4:], job["seed"])
    fl_method = "fedavg" if job["method"] == "fedavg" else "fedavg_dp"
    res = run_federated(fl_method, clients, test, job["seed"], init_state=init, target_eps=job["target"])
    res.update(dataset=job["dataset"], pilot_method=job["method"], runtime_s=time.time() - t0,
               n_public=int(len(public[1])))
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    eps = f" sigma={res['sigma']:.2f} eps={res['epsilon_worst']:.2f}/{res['epsilon_worst_prv']:.2f}" \
        if "epsilon_worst" in res else ""
    return f"{job['out']}: f1={res['f1']:.4f} auc={res['auc']:.4f}{eps} ({res['runtime_s']:.0f}s)"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="run only the first N jobs (smoke test)")
    args = p.parse_args()
    todo = list(jobs())[:args.limit]
    print(f"{len(todo)} jobs", flush=True)
    with Pool(args.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
