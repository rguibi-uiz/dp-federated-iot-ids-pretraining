"""Recover PR-AUC for the 30-seed contrastive confirmatory runs whose stored JSON predates that metric
(Edge-IIoTset, TON-IoT), made before correction v2 (train-split preprocessing; now in archive/ssl_trainsplit_preproc/). Each run is re-executed deterministically with the stored configuration; PR-AUC is
kept only if every stored metric is reproduced exactly. Stored outputs are never modified.

    python scripts/confirmatory_prauc.py --workers 16   # resumable; writes results/confirmatory_rerun/
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "results/confirmatory_rerun"
CHECK = ["f1", "auc", "precision", "recall", "fpr", "accuracy", "tn", "fp", "fn", "tp"]
JOBS = [(ds, m, s) for ds in ("edgeiiot", "toniot") for m in ("fedavg_dp_s1", "fed_cssl_dp_w5_s1") for s in range(100, 130)]


def run(job):
    import torch
    torch.set_num_threads(1)
    from fedcssl.data import build_clients
    from fedcssl.train import run_federated
    ds, m, s = job
    out = f"{OUT}/{ds}/{m}/seed_{s}.json"
    if os.path.exists(out):
        return out + " (exists)"
    stored = json.load(open(f"archive/ssl_trainsplit_preproc/outputs/{ds}/lf0.05/{m}/seed_{s}.json"))
    clients, _, test = build_clients(ds, s, label_frac=0.05, preprocess="trainsplit")
    method = "fed_cssl_dp" if m.startswith("fed_cssl") else "fedavg_dp"
    res = run_federated(method, clients, test, s, sigma=1.0, warmup=5 if method == "fed_cssl_dp" else None)
    diffs = {k: abs(res[k] - stored[k]) for k in CHECK}
    rec = {"dataset": ds, "method": m, "seed": s, "max_abs_diff": max(diffs.values()), "diffs": diffs,
           "reproduced": max(diffs.values()) == 0.0, "pr_auc": res["pr_auc"], "tpr_at_fpr1": res["tpr_at_fpr1"]}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rec, open(out, "w"), indent=1)
    return f"{out}: reproduced={rec['reproduced']} max|diff|={rec['max_abs_diff']:.1e}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    with Pool(a.workers) as pool:
        for line in pool.imap_unordered(run, JOBS):
            print(line, flush=True)
