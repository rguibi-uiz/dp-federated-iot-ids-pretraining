"""Confirmatory test of public supervised pretraining.
See reports/PREDECLARED_public_confirmatory.md.

    python run_public_confirm.py --workers 16
Output: outputs_public_confirm/<setting>/<method>[_eps<t>]/seed_<s>.json
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import torch

SEEDS = range(200, 210)
TARGETS = [3.0, 8.0]
# setting name -> (dataset, public_frac, mode)
SETTINGS = {f"{ds}_rand{f:g}": (ds, f, "random") for f in (0.05, 0.2) for ds in ("edgeiiot", "toniot", "botiot")}
SETTINGS["toniot_srcip0.2"] = ("toniot", 0.2, "srcip")


def jobs():
    for setting in SETTINGS:
        for seed in SEEDS:
            specs = [(m, t) for m in ("scratch", "pub_sup") for t in TARGETS] + [("fedavg", None)]
            for method, target in specs:
                name = method if target is None else f"{method}_eps{target:g}"
                out = f"outputs_public_confirm/{setting}/{name}/seed_{seed}.json"
                if not os.path.exists(out):
                    yield dict(setting=setting, seed=seed, method=method, target=target, out=out)


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import run_federated

    t0 = time.time()
    dataset, frac, mode = SETTINGS[job["setting"]]
    clients, public, test = build_public_private(dataset, job["seed"], public_frac=frac, mode=mode)
    init = pretrain_public(public, "sup", job["seed"]) if job["method"] == "pub_sup" else None
    fl_method = "fedavg" if job["method"] == "fedavg" else "fedavg_dp"
    res = run_federated(fl_method, clients, test, job["seed"], init_state=init, target_eps=job["target"])
    res.update(dataset=dataset, setting=job["setting"], public_frac=frac, public_mode=mode,
               confirm_method=job["method"], n_public=int(len(public[1])), runtime_s=time.time() - t0)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    eps = f" eps={res['epsilon_worst']:.2f}" if "epsilon_worst" in res else ""
    return f"{job['out']}: f1={res['f1']:.4f} auc={res['auc']:.4f}{eps} ({res['runtime_s']:.0f}s)"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    todo = list(jobs())
    print(f"{len(todo)} jobs", flush=True)
    with Pool(args.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
