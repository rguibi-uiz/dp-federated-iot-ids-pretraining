"""Revision R1, Part G (R1.5), exploratory: client-level DP (DP-FedAvg) for one setting.
Edge-IIoTset, random 5% public pool, seeds 200-209, Scratch and Public + DP. Each round every client participates
independently with probability q = 0.6 (drawn from a data-independent RNG); a participant trains one non-private
local epoch (the paper's supervised step), its model update is clipped to L2 norm S = 1, the server adds Gaussian
noise N(0, (sigma*S)^2) to the sum and divides by the expected number of participants q*K. Sigma is calibrated with
the RDP accountant (Poisson rate q, 30 steps) so that the client-level epsilon is 8 at delta = 1e-5: the guarantee
covers ALL records of a client, not one record.

    python scripts/revision_r1/client_level.py --workers 10
Output: results/revision_r1/client_level/<arm>/seed_<s>.json (+ .npz)
"""
import argparse
import copy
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

Q, S, TARGET, ROUNDS = 0.6, 1.0, 8.0, 30
SEEDS = range(200, 210)
OUT = "results/revision_r1/client_level"


def calibrate(target=TARGET, delta=1e-5):
    from opacus.accountants import RDPAccountant
    def eps(sigma):
        acc = RDPAccountant()
        acc.history = [(sigma, Q, ROUNDS)]
        return acc.get_epsilon(delta)
    lo, hi = 0.3, 64.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if eps(mid) <= target else (mid, hi)
    return hi, eps(hi)


def run(job):
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import HP, evaluate, set_seed, supervised, supervised_params
    from src.model import FedCSSLModel
    t0 = time.time()
    seed = job["seed"]
    clients, public, test = build_public_private("edgeiiot", seed, public_frac=0.05, mode="random", preprocess="public")
    init = pretrain_public(public, "sup", seed) if job["arm"] == "pub_sup" else None
    set_seed(seed)
    model = FedCSSLModel(public[0].shape[1], HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
    if init is not None:
        model.load_state_dict(init)
    sigma, eps = calibrate()
    sel_rng = np.random.default_rng(seed + 31_337)            # participation: data-independent
    noise = torch.Generator().manual_seed(seed + 4242)
    K = len(clients)
    participants = []
    for _ in range(ROUNDS):
        sel = [k for k in range(K) if sel_rng.random() < Q]
        participants.append(len(sel))
        glob = [p.detach().clone() for p in supervised_params(model)]
        total = [torch.zeros_like(p) for p in glob]
        for k in sel:
            local = copy.deepcopy(model)
            supervised(local, clients[k]["X_l"], clients[k]["y_l"])
            upd = [pl.detach() - pg for pl, pg in zip(supervised_params(local), glob)]
            norm = torch.sqrt(sum((u ** 2).sum() for u in upd))
            scale = min(1.0, S / (float(norm) + 1e-12))
            for t, u in zip(total, upd):
                t.add_(u * scale)
        with torch.no_grad():
            for p, g, t in zip(supervised_params(model), glob, total):
                p.copy_(g + (t + sigma * S * torch.randn(t.shape, generator=noise)) / (Q * K))
    res = {"arm": job["arm"], "seed": seed, "sigma": sigma, "epsilon_client_level": eps, "q": Q, "S": S,
           "participants_per_round": participants, **evaluate(model, *test, return_scores=True)}
    scores, pred = res.pop("_scores"), res.pop("_pred")
    res["runtime_s"] = time.time() - t0
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    np.savez_compressed(job["out"].replace(".json", ".npz"), scores=scores, pred=pred)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    return f"{job['out']}: auc={res['auc']:.4f} sigma={sigma:.2f} eps={eps:.2f} ({res['runtime_s']:.0f}s)"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    todo = [dict(arm=arm, seed=s, out=f"{OUT}/{arm}/seed_{s}.json") for arm, s in itertools.product(("scratch", "pub_sup"), SEEDS)
            if not os.path.exists(f"{OUT}/{arm}/seed_{s}.json")]
    print(f"{len(todo)} jobs", flush=True)
    with Pool(a.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
