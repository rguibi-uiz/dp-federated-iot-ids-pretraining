"""Revision R1, Part F1 (R2.4), exploratory: number of clients, participation and feature-distribution skew.
Edge-IIoTset and TON-IoT, random 5% public pool, epsilon = 3, seeds 200-209, Scratch and Public + DP.

    python scripts/revision_r1/sensitivity.py --workers 14
Output: results/revision_r1/sensitivity/<dataset>/<config>/<arm>/seed_<s>.json (+ .npz)
The "base" config (10 clients, 6 per round, label skew alpha 0.5) rebuilds exactly the clients of
outputs_public_confirm_v2 and serves as a reproduction check.
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

DATASETS = ("edgeiiot", "toniot")
SEEDS = range(200, 210)
ARMS = ("scratch", "pub_sup")
# name -> (num_clients, min_size, client_fraction, partition, alpha)
CONFIGS = {
    "base": (10, 200, 0.6, "label", 0.5),
    "K20": (20, 200, 0.6, "label", 0.5),
    "K50": (50, 50, 0.6, "label", 0.5),   # deviation: min 100 infeasible for 8 of 20 (dataset, seed) pairs; 50 for all seeds
    "part0.3": (10, 200, 0.3, "label", 0.5),
    "part1.0": (10, 200, 1.0, "label", 0.5),
    "feat0.1": (10, 200, 0.6, "feature", 0.1),
    "feat0.5": (10, 200, 0.6, "feature", 0.5),
}
OUT = "results/revision_r1/sensitivity"


def feature_partition(clusters, num_clients, alpha, rng, min_size, max_trials=1000):
    """Each k-means cluster's records split over the clients with Dirichlet(alpha) proportions."""
    for _ in range(max_trials):
        parts = [[] for _ in range(num_clients)]
        for c in np.unique(clusters):
            idx = rng.permutation(np.where(clusters == c)[0])
            cuts = (np.cumsum(rng.dirichlet(np.full(num_clients, alpha))) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p, dtype=np.int64) for p in parts]
    raise ValueError("no feature partition satisfies min_size")


def build(ds, seed, cfg):
    from fedcssl.data import DATA_ROOT, dirichlet_partition, load_split
    from fedcssl.public import fit_public_preprocessing, split_public_private
    K, min_size, _, kind, alpha = CONFIGS[cfg]
    X, y, X_test, y_test = load_split(ds)
    rng = np.random.default_rng(seed)
    pub, priv = split_public_private(ds, y, rng, 0.05, "random")
    Xraw = np.load(os.path.join(DATA_ROOT, ds, "Xraw_train.npy"))
    z, _ = fit_public_preprocessing(Xraw[pub])
    Xp, yp = z(Xraw[priv]), y[priv]
    Xpub = z(Xraw[pub])
    if kind == "label":
        parts = dirichlet_partition(yp, K, alpha, rng, min_size=min_size)
    else:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=8, n_init=10, random_state=seed).fit(Xpub)   # fitted on public records only
        parts = feature_partition(km.predict(Xp), K, alpha, rng, min_size)
    clients = [{"X_l": Xp[p], "y_l": yp[p], "X_u": Xp[:0], "m": int(len(p))} for p in parts]
    return clients, (Xpub, y[pub]), (z(np.load(os.path.join(DATA_ROOT, ds, "Xraw_test.npy"))), y_test)


def jobs():
    for ds, cfg, arm, seed in itertools.product(DATASETS, CONFIGS, ARMS, SEEDS):
        out = f"{OUT}/{ds}/{cfg}/{arm}/seed_{seed}.json"
        if not os.path.exists(out):
            yield dict(dataset=ds, cfg=cfg, arm=arm, seed=seed, out=out)


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import pretrain_public
    from fedcssl.train import HP, run_federated
    t0 = time.time()
    clients, public, test = build(job["dataset"], job["seed"], job["cfg"])
    init = pretrain_public(public, "sup", job["seed"]) if job["arm"] == "pub_sup" else None
    old = HP["client_fraction"]
    HP["client_fraction"] = CONFIGS[job["cfg"]][2]
    try:
        res = run_federated("fedavg_dp", clients, test, job["seed"], init_state=init, target_eps=3.0, return_scores=True)
    finally:
        HP["client_fraction"] = old
    res.pop("history", None)
    scores, pred = res.pop("_scores"), res.pop("_pred")
    sizes = [len(c["y_l"]) for c in clients]
    res.update(job, client_sizes=sizes, client_attack_frac=[float(c["y_l"].mean()) for c in clients],
               runtime_s=time.time() - t0)
    res.pop("out")
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    np.savez_compressed(job["out"].replace(".json", ".npz"), scores=scores, pred=pred)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    return f"{job['out']}: auc={res['auc']:.4f} sigma={res['sigma']:.2f} ({res['runtime_s']:.0f}s)"


def safe_run(job):
    try:
        return run(job)
    except Exception as e:   # a failed job is logged and reported, never silently dropped
        return f"FAILED {job['out']}: {type(e).__name__}: {e}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    todo = list(jobs())
    print(f"{len(todo)} jobs", flush=True)
    with Pool(a.workers) as pool:
        for line in pool.imap_unordered(safe_run, todo):
            print(line, flush=True)
