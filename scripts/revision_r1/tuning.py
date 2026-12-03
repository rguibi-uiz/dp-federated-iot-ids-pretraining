"""Revision R1, Part C (R1.1): DP-SGD learning rate and clipping norm tuned on public data only, then the
pre-declared public-pretraining family re-tested with the tuned settings (reports/PREDECLARED_revision_r1.md).

    python scripts/revision_r1/tuning.py --phase proxy  --workers 14   # 756 proxy runs on public data only
    python scripts/revision_r1/tuning.py --phase select                # writes reports/revision_r1/tuning_selection.json
    python scripts/revision_r1/tuning.py --phase final  --workers 14   # tuned runs on the private clients, seeds 200-209

Deviation (recorded in every proxy result as `min_size`): when no Dirichlet partition with at least 20 records per
proxy client exists (Bot-IoT 5% pool, Public + DP proxy), the minimum is lowered to 10, then 5.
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

from run_public_confirm import SETTINGS  # noqa: E402

LRS, CLIPS = (3e-4, 1e-3, 3e-3), (0.25, 1.0, 4.0)
DEFAULT = (1e-3, 1.0)
TARGETS = (3.0, 8.0)
ARMS = ("scratch", "pub_sup")
TUNING_SEEDS = (950, 951, 952)
FINAL_SEEDS = range(200, 210)
OUT = "results/revision_r1/tuning"
SELECTION = "reports/revision_r1/tuning_selection.json"


def cfg_name(lr, clip):
    return f"lr{lr:g}_C{clip:g}"


def partition(y, rng):
    from fedcssl.data import dirichlet_partition
    for m in (20, 10, 5):
        try:
            return dirichlet_partition(y, 10, 0.5, rng, min_size=m), m
        except ValueError:
            continue
    raise ValueError("no proxy partition")


def proxy_data(setting, tseed, arm):
    """Public pool of the tuning seed, split 80/20 (stratified) into P_fit / P_val; proxy clients from P_fit
    (scratch) or from one half of P_fit, the other half being the pretraining set (pub_sup)."""
    from fedcssl.public import build_public_private
    ds, frac, mode = SETTINGS[setting]
    _, (X, y), _ = build_public_private(ds, tseed, public_frac=frac, mode=mode, preprocess="public")
    rng = np.random.default_rng(tseed + 10_000)
    fit, val = [], []
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0])
        n_val = int(round(0.2 * len(idx)))
        val.append(idx[:n_val])
        fit.append(idx[n_val:])
    fit, val = rng.permutation(np.concatenate(fit)), np.concatenate(val)
    pre = None
    if arm == "pub_sup":
        pre, fit = fit[: len(fit) // 2], fit[len(fit) // 2:]
    parts, m = partition(y[fit], rng)
    clients = [{"X_l": X[fit][p], "y_l": y[fit][p], "X_u": X[:0], "m": int(len(p))} for p in parts]
    public = (X[pre], y[pre]) if pre is not None else None
    return clients, public, (X[val], y[val]), m


def run_tuned(clients, public, test, seed, target, lr, clip, return_scores=False):
    """Public pretraining (if any) with the paper's settings, then federated DP-SGD with (lr, clip)."""
    from fedcssl.public import pretrain_public
    from fedcssl.train import HP, run_federated
    init = pretrain_public(public, "sup", seed) if public is not None else None
    old = HP["lr"], HP["max_grad_norm"]
    HP["lr"], HP["max_grad_norm"] = lr, clip
    try:
        return run_federated("fedavg_dp", clients, test, seed, init_state=init, target_eps=target,
                             return_scores=return_scores)
    finally:
        HP["lr"], HP["max_grad_norm"] = old


def proxy_jobs():
    for setting, target, arm, (lr, clip), ts in itertools.product(SETTINGS, TARGETS, ARMS,
                                                                    itertools.product(LRS, CLIPS), TUNING_SEEDS):
        out = f"{OUT}/proxy/{setting}/{arm}_eps{target:g}/{cfg_name(lr, clip)}/tseed_{ts}.json"
        if not os.path.exists(out):
            yield dict(phase="proxy", setting=setting, target=target, arm=arm, lr=lr, clip=clip, seed=ts, out=out)


def final_jobs():
    sel = json.load(open(SELECTION))
    for setting, target, arm, seed in itertools.product(SETTINGS, TARGETS, ARMS, FINAL_SEEDS):
        lr, clip = sel[setting][f"{arm}_eps{target:g}"]["selected"]
        out = f"{OUT}/final/{setting}/{arm}_eps{target:g}/seed_{seed}.json"
        if not os.path.exists(out):
            yield dict(phase="final", setting=setting, target=target, arm=arm, lr=lr, clip=clip, seed=seed, out=out)


def run(job):
    torch.set_num_threads(1)
    t0 = time.time()
    if job["phase"] == "proxy":
        clients, public, val, m = proxy_data(job["setting"], job["seed"], job["arm"])
        res = run_tuned(clients, public, val, job["seed"], job["target"], job["lr"], job["clip"])
        res["min_size"] = m
    else:
        from fedcssl.public import build_public_private
        ds, frac, mode = SETTINGS[job["setting"]]
        clients, public, test = build_public_private(ds, job["seed"], public_frac=frac, mode=mode, preprocess="public")
        res = run_tuned(clients, public if job["arm"] == "pub_sup" else None, test, job["seed"], job["target"],
                        job["lr"], job["clip"], return_scores=True)
    res.pop("history", None)
    scores, pred = res.pop("_scores", None), res.pop("_pred", None)
    res.update({k: job[k] for k in ("phase", "setting", "target", "arm", "lr", "clip")}, runtime_s=time.time() - t0)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    if scores is not None:
        np.savez_compressed(job["out"].replace(".json", ".npz"), scores=scores, pred=pred)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    return f"{job['out']}: auc={res['auc']:.4f} eps={res['epsilon_worst']:.2f} ({res['runtime_s']:.0f}s)"


def select():
    sel = {}
    for setting, target, arm in itertools.product(SETTINGS, TARGETS, ARMS):
        scores = {}
        for lr, clip in itertools.product(LRS, CLIPS):
            vals = [json.load(open(f"{OUT}/proxy/{setting}/{arm}_eps{target:g}/{cfg_name(lr, clip)}/tseed_{ts}.json"))["auc"]
                    for ts in TUNING_SEEDS]
            scores[cfg_name(lr, clip)] = float(np.mean(vals))
        best = max(scores.values())
        chosen = DEFAULT if np.isclose(scores[cfg_name(*DEFAULT)], best) else \
            next((lr, c) for lr, c in itertools.product(LRS, CLIPS) if scores[cfg_name(lr, c)] == best)
        sel.setdefault(setting, {})[f"{arm}_eps{target:g}"] = {"selected": list(chosen), "proxy_val_auc": scores}
    os.makedirs(os.path.dirname(SELECTION), exist_ok=True)
    json.dump(sel, open(SELECTION, "w"), indent=1)
    for s, d in sel.items():
        print(s, {k: v["selected"] for k, v in d.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["proxy", "select", "final"], required=True)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    if a.phase == "select":
        select()
        sys.exit()
    todo = list(proxy_jobs() if a.phase == "proxy" else final_jobs())
    print(f"{len(todo)} jobs", flush=True)
    with Pool(a.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
