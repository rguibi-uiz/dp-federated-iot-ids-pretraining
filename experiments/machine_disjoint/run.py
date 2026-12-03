"""Machine-disjoint evaluation (protocol v1, PREDECLARED_MACHINE_DISJOINT.md). Reuses the paper's model,
public pretraining and federated DP-SGD code unchanged; only the data partition differs.

    python experiments/machine_disjoint/run.py --workers 16            # all runs (skips existing results)
    python experiments/machine_disjoint/run.py --smoke                 # one short run, not a result
Output: results/machine_disjoint/runs/<ds>/split<k>/<method>/seed_<s>.json (+ .npz with scores and decisions)
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEEDS = range(500, 505)
TARGETS = [3.0, 8.0]
NUM_CLIENTS, ALPHA = 10, 0.5
OUT = "results/machine_disjoint/runs"
METHODS = [("public_only", None), ("fedavg", None)] + [(m, t) for m in ("scratch", "pub_sup") for t in TARGETS]


def build(ds, k, seed):
    """Clients, public pool and test set for outer split k and training seed `seed`."""
    from fedcssl.data import dirichlet_partition
    from fedcssl.public import fit_public_preprocessing
    from split import EXCLUDED_COLUMNS, MANIFEST, load_pooled, partition_indices

    split = json.load(open(MANIFEST))["datasets"][ds]["splits"][k]
    Xraw, y, g, cols = load_pooled(ds)
    keep_cols = [i for i, c in enumerate(cols) if c not in EXCLUDED_COLUMNS[ds]]
    Xraw = Xraw[:, keep_cols]
    idx = partition_indices(g, split)
    z, kept = fit_public_preprocessing(Xraw[idx["public"]])      # public rows only
    rng = np.random.default_rng(seed)
    priv = idx["private"]
    Xp, yp = z(Xraw[priv]), y[priv]
    clients = [{"X_l": Xp[c], "y_l": yp[c], "X_u": Xp[:0], "m": int(len(c))}   # m: declared (public) size
               for c in dirichlet_partition(yp, NUM_CLIENTS, ALPHA, rng)]
    public = (z(Xraw[idx["public"]]), y[idx["public"]])
    test = (z(Xraw[idx["test"]]), y[idx["test"]])
    features = [cols[keep_cols[i]] for i in np.where(kept)[0]]
    return clients, public, test, features


def jobs():
    from split import MANIFEST
    man = json.load(open(MANIFEST))["datasets"]
    for ds, d in man.items():
        for s in d["splits"]:
            for seed in SEEDS:
                for method, target in METHODS:
                    name = method if target is None else f"{method}_eps{target:g}"
                    out = f"{OUT}/{ds}/split{s['k']}/{name}/seed_{seed}.json"
                    if not os.path.exists(out):
                        yield dict(dataset=ds, k=s["k"], seed=seed, method=method, target=target, out=out)


def run(job, rounds=None):
    torch.set_num_threads(1)
    from fedcssl.public import pretrain_public
    from fedcssl.train import HP, evaluate, run_federated
    from src.model import FedCSSLModel

    HP["exact_steps"] = True            # pre-declared: ceil(m/B) Poisson steps per epoch, integer arithmetic
    if rounds is not None:
        HP["rounds"] = rounds
    t0 = time.time()
    clients, public, test, features = build(job["dataset"], job["k"], job["seed"])
    init = pretrain_public(public, "sup", job["seed"]) if job["method"] in ("pub_sup", "public_only") else None
    if job["method"] == "public_only":
        model = FedCSSLModel(public[0].shape[1], HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
        model.load_state_dict(init)
        res = {"method": "public_only", "seed": job["seed"], **evaluate(model, *test, return_scores=True)}
    else:
        fl = "fedavg" if job["method"] == "fedavg" else "fedavg_dp"
        res = run_federated(fl, clients, test, job["seed"], init_state=init, target_eps=job["target"],
                            return_scores=True)
    res.update(dataset=job["dataset"], split=job["k"], md_method=job["method"], target=job["target"],
               protocol="machine-disjoint-v1", exact_steps=HP["exact_steps"], rounds=HP["rounds"],
               n_public=int(len(public[1])), public_attack_frac=float(public[1].mean()),
               n_private=int(sum(len(c["y_l"]) for c in clients)), n_test=int(len(test[1])),
               test_attack_frac=float(test[1].mean()), n_features=len(features), features=features,
               runtime_s=time.time() - t0)
    scores, pred = res.pop("_scores"), res.pop("_pred")
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    np.savez_compressed(job["out"].replace(".json", ".npz"), scores=scores, pred=pred)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    eps = f" eps_rdp={res['epsilon_worst']:.3f}" if "epsilon_worst" in res else ""
    return f"{job['out']}: auc={res['auc']:.4f}{eps} ({res['runtime_s']:.0f}s)"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="one 2-round DP run written to results/machine_disjoint/smoke/")
    p.add_argument("--seeds", default=None, help="e.g. 505-509 (revision R1, Part F2: added replicates)")
    a = p.parse_args()
    if a.seeds:
        lo, hi = map(int, a.seeds.split("-"))
        SEEDS = range(lo, hi + 1)
    if a.smoke:
        print(run(dict(dataset="toniot", k=0, seed=0, method="pub_sup", target=3.0,
                       out="results/machine_disjoint/smoke/toniot_split0_pub_sup_eps3_seed0.json"), rounds=2))
        sys.exit()
    todo = list(jobs())
    print(f"{len(todo)} jobs", flush=True)
    with Pool(a.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
