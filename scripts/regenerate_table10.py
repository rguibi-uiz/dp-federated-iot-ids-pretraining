"""Re-execute every run behind manuscript Table 10 (identical seeds and code path) and save float32 test
scores plus the exact argmax decisions. Each re-execution must reproduce the stored metrics exactly;
the comparison is written to reports/final_audit/table10_reproduction.json.

    python scripts/regenerate_table10.py --workers 16
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
SETTINGS = [("outputs_public_confirm_v2", s, "random", 0.05, range(200, 210))
            for s in ("edgeiiot_rand0.05", "toniot_rand0.05", "botiot_rand0.05")]
SETTINGS += [("outputs_public_srcip_v2", s, "srcip", 0.2, range(300, 310)) for s in ("edgeiiot", "toniot", "botiot")]
METHODS = ["scratch_eps3", "pub_sup_eps3", "public_only", "fedavg"]
OUT = "results/table10_rerun"
KEYS = ["tn", "fp", "fn", "tp", "auc", "pr_auc", "tpr_at_fpr1", "f1"]


def run(job):
    import torch
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import evaluate, run_federated
    from src.model import FedCSSLModel
    root, setting, mode, frac, method, seed = job
    ds = setting.split("_")[0]
    clients, public, test = build_public_private(ds, seed, public_frac=frac, mode=mode, preprocess="public")
    init = pretrain_public(public, "sup", seed) if method in ("pub_sup_eps3", "public_only") else None
    if method == "public_only":
        m = FedCSSLModel(public[0].shape[1], 128, 64, 32, 2)
        m.load_state_dict(init)
        res = evaluate(m, *test, return_scores=True)
    else:
        res = run_federated("fedavg" if method == "fedavg" else "fedavg_dp", clients, test, seed, init_state=init,
                            target_eps=3.0 if method.endswith("eps3") else None, return_scores=True)
    d = f"{OUT}/{root}/{setting}/{method}"
    os.makedirs(d, exist_ok=True)
    np.save(f"{d}/seed_{seed}_scores32.npy", res["_scores"])
    np.save(f"{d}/seed_{seed}_pred.npy", res["_pred"])
    stored = json.load(open(f"{root}/{setting}/{method}/seed_{seed}.json"))
    diff = max(abs(float(res[k]) - float(stored[k])) for k in KEYS)
    out = {"run": f"{root}/{setting}/{method}/seed_{seed}", "max_abs_diff": diff,
           "pred_matches_confusion": int((res["_pred"] == 1).sum()) == stored["tp"] + stored["fp"]}
    json.dump(out, open(f"{d}/seed_{seed}_check.json", "w"))   # written last: marks the run as complete
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    jobs = [(r, s, mo, f, m, k) for r, s, mo, f, seeds in SETTINGS for m in METHODS for k in seeds]
    done = lambda j: os.path.exists(f"{OUT}/{j[0]}/{j[1]}/{j[4]}/seed_{j[5]}_check.json")
    todo = [j for j in jobs if not done(j)]   # resumable: completed runs are skipped
    print(len(todo), "of", len(jobs), "runs to execute", flush=True)
    with Pool(args.workers) as pool:
        list(pool.imap_unordered(run, todo))
    out = [json.load(open(f"{OUT}/{j[0]}/{j[1]}/{j[4]}/seed_{j[5]}_check.json")) for j in jobs]
    json.dump({"tolerance": 0.0, "runs": out}, open("reports/final_audit/table10_reproduction.json", "w"), indent=1)
    print(len(out), "runs; max |diff| =", max(r["max_abs_diff"] for r in out),
          "; all decisions consistent:", all(r["pred_matches_confusion"] for r in out))
