"""E2 (exploratory, non-private): linear-probe quality of federated encoders.

Encoders are trained for 30 federated rounds (6 of 10 clients per round, FedAvg) on the setup-A
pools (20% labeled / 80% unlabeled), then frozen. A logistic regression on the frozen 64-d
features of the pooled labeled data is evaluated on the test set.
See reports/PLAN_2026-10-27_audit_corrections.md (E2).

    python run_linear_probe.py --workers 6
Output: outputs_probe/<dataset>/<encoder>/seed_<s>.json
"""

import argparse
import copy
import json
import os
import random
from multiprocessing import Pool

import numpy as np
import torch

DATASETS = ["edgeiiot", "toniot", "botiot"]
ENCODERS = ["random", "contrastive", "masked_reconstruction", "supervised"]
SEEDS = range(5)


def train_encoder(kind, clients, input_dim, seed):
    from fedcssl.train import HP, FedMFRModel, average, cssl_pretrain, mfr_pretrain, set_seed, supervised
    set_seed(seed)
    model = FedMFRModel(input_dim, HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
    if kind == "random":
        return model
    K = len(clients)
    for _ in range(HP["rounds"]):
        selected = random.sample(range(K), max(1, int(HP["client_fraction"] * K)))
        states, sizes = [], []
        for k in selected:
            local = copy.deepcopy(model)
            c = clients[k]
            if kind == "contrastive":
                cssl_pretrain(local, c["X_u"]); n = len(c["X_u"])
            elif kind == "masked_reconstruction":
                mfr_pretrain(local, c["X_u"]); n = len(c["X_u"])
            else:  # supervised reference: non-private FedAvg on the labeled pools
                supervised(local, c["X_l"], c["y_l"]); n = len(c["y_l"])
            states.append(copy.deepcopy(local.state_dict()))
            sizes.append(n)
        model.load_state_dict(average(states, sizes))
    return model


def run(job):
    torch.set_num_threads(1)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, roc_auc_score
    from fedcssl.data import build_clients
    ds, kind, seed, out = job
    clients, _, (X_test, y_test) = build_clients(ds, seed, label_frac=0.2)
    model = train_encoder(kind, clients, X_test.shape[1], seed)
    model.eval()
    with torch.no_grad():
        feat = lambda X: model.encoder(torch.from_numpy(X).float()).numpy()
        Xl = np.concatenate([c["X_l"] for c in clients])
        yl = np.concatenate([c["y_l"] for c in clients])
        probe = LogisticRegression(max_iter=3000).fit(feat(Xl), yl)
        p = probe.predict_proba(feat(X_test))[:, 1]
    res = {"dataset": ds, "encoder": kind, "seed": seed, "auc": float(roc_auc_score(y_test, p)),
           "f1": float(f1_score(y_test, p > 0.5)), "n_labeled": int(len(yl))}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    return f"{out}: auc={res['auc']:.4f} f1={res['f1']:.4f}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    todo = [(ds, k, s, f"outputs_probe/{ds}/{k}/seed_{s}.json") for ds in DATASETS for k in ENCODERS for s in SEEDS
            if not os.path.exists(f"outputs_probe/{ds}/{k}/seed_{s}.json")]
    print(len(todo), "jobs", flush=True)
    with Pool(args.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
