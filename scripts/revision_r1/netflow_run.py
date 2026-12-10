"""Revision R1, Part D (R1.4): public pretraining with genuinely external public data (NetFlow-v3).
D1: private NF-ToN-IoT-v3, public NF-BoT-IoT-v3; D2: private NF-BoT-IoT-v3, public NF-ToN-IoT-v3; reference: public pool
drawn from the private dataset's own training rows. Pool sizes 5% and 20% of the private training size; seeds 700-709.

    python scripts/revision_r1/netflow_run.py --workers 16
Output: results/revision_r1/netflow/<setting>/<method>/seed_<s>.json (+ .npz)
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

D = "data_netflow"
PRIVATE_N = 50_000
SEEDS = range(700, 710)
FRACS = (0.05, 0.2)
# setting -> (private dataset, public source: a dataset name or "self")
SETTINGS = {}
for f in FRACS:
    SETTINGS[f"d1_ton_from_bot_{f:g}"] = ("nf_toniot_v3", "nf_botiot_v3", f)
    SETTINGS[f"d2_bot_from_ton_{f:g}"] = ("nf_botiot_v3", "nf_toniot_v3", f)
    SETTINGS[f"ref_ton_self_{f:g}"] = ("nf_toniot_v3", "self", f)
    SETTINGS[f"ref_bot_self_{f:g}"] = ("nf_botiot_v3", "self", f)
METHODS = [("public_only", None), ("fedavg", None)] + [(m, t) for m in ("scratch", "pub_sup") for t in (3.0, 8.0)]
OUT = "results/revision_r1/netflow"


def load(name):
    """Non-finite values (617 infinite and 95 missing entries in NF-BoT-IoT-v3, none in NF-ToN-IoT-v3) are treated
    as missing and imputed with the median fitted on the public pool, like every missing value in the study."""
    X = np.load(f"{D}/{name}/X.npy")
    X[~np.isfinite(X)] = np.nan
    return X, np.load(f"{D}/{name}/y.npy")


def private_split(name):
    """Fixed private set (balanced, at most PRIVATE_N records) split once 80/20, stratified (default_rng(2026))."""
    X, y = load(name)
    rng = np.random.default_rng(2026)
    per = min(PRIVATE_N // 2, int((y == 0).sum()), int((y == 1).sum()))
    tr, te = [], []
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0])[:per]
        n_te = int(round(0.2 * per))
        te.append(idx[:n_te]); tr.append(idx[n_te:])
    tr, te = rng.permutation(np.concatenate(tr)), np.sort(np.concatenate(te))
    return X, y, tr, te


def build(setting, seed):
    from fedcssl.data import dirichlet_partition
    from fedcssl.public import fit_public_preprocessing
    priv_name, pub_name, frac = SETTINGS[setting]
    X, y, tr, te = private_split(priv_name)
    rng = np.random.default_rng(seed)
    n_pub = int(round(frac * len(tr)))
    if pub_name == "self":
        perm = rng.permutation(tr)
        pub_idx, priv_idx = perm[:n_pub], perm[n_pub:]
        Xpub_raw, ypub = X[pub_idx], y[pub_idx]
    else:
        Xq, yq = load(pub_name)
        per = min(n_pub // 2, int((yq == 0).sum()), int((yq == 1).sum()))
        sel = np.concatenate([rng.choice(np.where(yq == c)[0], per, replace=False) for c in (0, 1)])
        Xpub_raw, ypub = Xq[sel], yq[sel]
        priv_idx = tr
    z, kept = fit_public_preprocessing(Xpub_raw)            # public records only
    Xp, yp = z(X[priv_idx]), y[priv_idx]
    min_size = 200 if len(yp) >= 10_000 else 50
    clients = [{"X_l": Xp[p], "y_l": yp[p], "X_u": Xp[:0], "m": int(len(p))}
               for p in dirichlet_partition(yp, 10, 0.5, rng, min_size=min_size)]
    return clients, (z(Xpub_raw), ypub), (z(X[te]), y[te]), int(kept.sum()), min_size


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import pretrain_public
    from fedcssl.train import HP, evaluate, run_federated
    from src.model import FedCSSLModel
    t0 = time.time()
    clients, public, test, n_feat, min_size = build(job["setting"], job["seed"])
    init = pretrain_public(public, "sup", job["seed"]) if job["method"] in ("pub_sup", "public_only") else None
    if job["method"] == "public_only":
        m = FedCSSLModel(public[0].shape[1], HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
        m.load_state_dict(init)
        res = {"method": "public_only", "seed": job["seed"], **evaluate(m, *test, return_scores=True)}
    else:
        res = run_federated("fedavg" if job["method"] == "fedavg" else "fedavg_dp", clients, test, job["seed"],
                            init_state=init, target_eps=job["target"], return_scores=True)
    res.pop("history", None)
    scores, pred = res.pop("_scores"), res.pop("_pred")
    res.update(setting=job["setting"], nf_method=job["method"], target=job["target"], n_public=int(len(public[1])),
               n_private=int(sum(len(c["y_l"]) for c in clients)), n_test=int(len(test[1])), n_features=n_feat,
               min_client_size=min_size, runtime_s=time.time() - t0)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    np.savez_compressed(job["out"].replace(".json", ".npz"), scores=scores, pred=pred)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    eps = f" eps={res['epsilon_worst']:.2f}" if "epsilon_worst" in res else ""
    return f"{job['out']}: auc={res['auc']:.4f}{eps} ({res['runtime_s']:.0f}s)"


def safe_run(job):
    try:
        return run(job)
    except Exception as e:
        return f"FAILED {job['out']}: {type(e).__name__}: {e}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--settings", nargs="*", default=list(SETTINGS))
    a = p.parse_args()
    todo = []
    for setting, (method, target), seed in itertools.product(a.settings, METHODS, SEEDS):
        name = method if target is None else f"{method}_eps{target:g}"
        out = f"{OUT}/{setting}/{name}/seed_{seed}.json"
        if not os.path.exists(out):
            todo.append(dict(setting=setting, method=method, target=target, seed=seed, out=out))
    print(f"{len(todo)} jobs", flush=True)
    with Pool(a.workers) as pool:
        for line in pool.imap_unordered(safe_run, todo):
            print(line, flush=True)
