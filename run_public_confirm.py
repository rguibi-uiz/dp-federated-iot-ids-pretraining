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

import numpy as np
import torch

SEEDS = range(200, 210)
TARGETS = [3.0, 8.0]
# setting name -> (dataset, public_frac, mode)
SETTINGS = {f"{ds}_rand{f:g}": (ds, f, "random") for f in (0.05, 0.2) for ds in ("edgeiiot", "toniot", "botiot")}
SETTINGS["toniot_srcip0.2"] = ("toniot", 0.2, "srcip")


def jobs(preprocess="legacy"):
    # legacy = the original pre-declared run (outputs_public_confirm/); public = corrected re-run
    # (outputs_public_confirm_v2/, reports/PLAN_2026-10-27_audit_corrections.md, part R1).
    root = "outputs_public_confirm" if preprocess == "legacy" else "outputs_public_confirm_v2"
    for setting in SETTINGS:
        for seed in SEEDS:
            specs = [(m, t) for m in ("scratch", "pub_sup") for t in TARGETS] + [("fedavg", None)]
            if preprocess == "public":
                specs.append(("public_only", None))
            for method, target in specs:
                name = method if target is None else f"{method}_eps{target:g}"
                out = f"{root}/{setting}/{name}/seed_{seed}.json"
                if not os.path.exists(out):
                    yield dict(setting=setting, seed=seed, method=method, target=target, out=out,
                               preprocess=preprocess)


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import evaluate, run_federated
    from src.model import FedCSSLModel

    t0 = time.time()
    dataset, frac, mode = SETTINGS[job["setting"]]
    pre = job.get("preprocess", "legacy")
    clients, public, test = build_public_private(dataset, job["seed"], public_frac=frac, mode=mode, preprocess=pre)
    init = pretrain_public(public, "sup", job["seed"]) if job["method"] in ("pub_sup", "public_only") else None
    keep_scores = pre == "public"
    if job["method"] == "public_only":
        model = FedCSSLModel(public[0].shape[1], 128, 64, 32, 2)
        model.load_state_dict(init)
        res = {"method": "public_only", "seed": job["seed"], **evaluate(model, *test, return_scores=keep_scores)}
    else:
        fl_method = "fedavg" if job["method"] == "fedavg" else "fedavg_dp"
        res = run_federated(fl_method, clients, test, job["seed"], init_state=init, target_eps=job["target"],
                            return_scores=keep_scores)
    res.update(dataset=dataset, setting=job["setting"], public_frac=frac, public_mode=mode, preprocess=pre,
               confirm_method=job["method"], n_public=int(len(public[1])), n_features=int(public[0].shape[1]),
               runtime_s=time.time() - t0)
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
