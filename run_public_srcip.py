"""Pre-declared test: public data from other machines + private federated DP.
See reports/PREDECLARED_public_srcip.md.

    python run_public_srcip.py --workers 16
Output: outputs_public_srcip/<dataset>/<method>[_eps<t>]/seed_<s>.json
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

DATASETS = ["edgeiiot", "toniot", "botiot"]
SEEDS = range(300, 310)
TARGETS = [3.0, 8.0]
PUBLIC_FRAC = 0.2


def jobs(preprocess="legacy"):
    # legacy = original pre-declared run; public = corrected re-run (plan part R2).
    root = "outputs_public_srcip" if preprocess == "legacy" else "outputs_public_srcip_v2"
    for ds in DATASETS:
        for seed in SEEDS:
            specs = [(m, t) for m in ("scratch", "pub_sup") for t in TARGETS] + [("fedavg", None), ("public_only", None)]
            for method, target in specs:
                name = method if target is None else f"{method}_eps{target:g}"
                out = f"{root}/{ds}/{name}/seed_{seed}.json"
                if not os.path.exists(out):
                    yield dict(dataset=ds, seed=seed, method=method, target=target, out=out, preprocess=preprocess)


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import evaluate, run_federated
    from src.model import FedCSSLModel

    t0 = time.time()
    pre = job.get("preprocess", "legacy")
    keep_scores = pre == "public"
    clients, public, test = build_public_private(job["dataset"], job["seed"], public_frac=PUBLIC_FRAC, mode="srcip",
                                                 preprocess=pre)
    init = pretrain_public(public, "sup", job["seed"]) if job["method"] in ("pub_sup", "public_only") else None
    if job["method"] == "public_only":
        model = FedCSSLModel(public[0].shape[1], 128, 64, 32, 2)
        model.load_state_dict(init)
        res = {"method": "public_only", "seed": job["seed"], **evaluate(model, *test, return_scores=keep_scores)}
    else:
        fl_method = "fedavg" if job["method"] == "fedavg" else "fedavg_dp"
        res = run_federated(fl_method, clients, test, job["seed"], init_state=init, target_eps=job["target"],
                            return_scores=keep_scores)
    res.update(dataset=job["dataset"], srcip_method=job["method"], n_public=int(len(public[1])), preprocess=pre,
               n_features=int(public[0].shape[1]),
               public_attack_frac=float(public[1].mean()), runtime_s=time.time() - t0)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    scores = res.pop("_scores", None)
    res.pop("_pred", None)   # decisions are not stored by this runner (Table 11 uses regenerate_table10.py)
    if scores is not None:
        np.save(job["out"].replace(".json", "_scores.npy"), scores.astype(np.float16))
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    eps = f" eps={res['epsilon_worst']:.2f}" if "epsilon_worst" in res else ""
    return f"{job['out']}: f1={res['f1']:.4f} auc={res['auc']:.4f}{eps} ({res['runtime_s']:.0f}s)"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--preprocess", default="legacy", choices=["legacy", "public"],
                   help="public: column selection/imputation/scaling fitted on the public pool only")
    args = p.parse_args()
    todo = list(jobs(args.preprocess))
    print(f"{len(todo)} jobs", flush=True)
    with Pool(args.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
