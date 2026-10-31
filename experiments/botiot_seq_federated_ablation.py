"""Exploratory diagnostic (not pre-declared, not confirmatory): FedAvg+DP on Bot-IoT at 20% labels, sigma = 1,
seeds 0-9, with and without the `seq` column. Same partition, labeled/unlabeled split and unlabeled-pool
preprocessing as the corrected main grid (correction v2); only the column set differs.
    python experiments/botiot_seq_federated_ablation.py --workers 4   # -> results/botiot_seq_ablation/
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "results/botiot_seq_ablation"


def run(job):
    import torch
    torch.set_num_threads(1)
    from fedcssl.data import DATA_ROOT, load_split, split_indices
    from fedcssl.public import fit_public_preprocessing
    from fedcssl.train import run_federated
    variant, seed = job
    out = f"{OUT}/{variant}/seed_{seed}.json"
    if os.path.exists(out):
        return out + " (exists)"
    _, y, _, y_test = load_split("botiot")
    cols = json.load(open(os.path.join(DATA_ROOT, "botiot", "raw_columns.json")))
    keep = [i for i, c in enumerate(cols) if not (variant == "without_seq" and c == "seq")]
    Xraw = np.load(os.path.join(DATA_ROOT, "botiot", "Xraw_train.npy"))[:, keep]
    Xraw_test = np.load(os.path.join(DATA_ROOT, "botiot", "Xraw_test.npy"))[:, keep]
    parts = split_indices(y, seed, label_frac=0.2)
    z, kept = fit_public_preprocessing(Xraw[np.concatenate([u for _, u in parts])])
    X = z(Xraw)
    clients = [{"X_l": X[l], "y_l": y[l], "X_u": X[u], "m": int(len(l))} for l, u in parts]
    res = run_federated("fedavg_dp", clients, (z(Xraw_test), y_test), seed, sigma=1.0)
    res.pop("history", None)
    res.update(variant=variant, n_features=int(kept.sum()))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    return f"{out}: auc={res['auc']:.4f} f1={res['f1']:.4f}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with Pool(a.workers) as pool:
        for line in pool.imap_unordered(run, [(v, s) for v in ("with_seq", "without_seq") for s in range(10)]):
            print(line, flush=True)
