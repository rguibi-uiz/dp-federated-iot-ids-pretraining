"""Run the main experiment grid in parallel; results already on disk are skipped.

    python run_grid.py --datasets edgeiiot --seeds 0-9 --workers 12
    python run_grid.py --datasets edgeiiot --seeds 0 --methods fed_cssl_dp --dry-run

Output: outputs/<dataset>/lf<label_frac>/<tag>/seed_<s>.json
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import torch

# fedprox / fedprox_dp are expanded over MUS.
METHODS = ["centralized", "fedavg", "fedavg_dp", "fedprox", "fedprox_dp", "fed_cssl", "fed_cssl_dp"]
MUS = [0.01, 0.1, 1.0]


def tag(method, mu, sigma, warmup=None, target_eps=None):
    t = method if not method.startswith("fedprox") else f"{method}_mu{mu:g}"
    if warmup is not None:
        t = f"{t}_w{warmup}"
    if not method.endswith("_dp"):
        return t
    return f"{t}_eps{target_eps:g}" if target_eps is not None else f"{t}_s{sigma:g}"


def jobs(args):
    for ds in args.datasets:
        for seed in args.seeds:
            for method in args.methods:
                mus = MUS if method.startswith("fedprox") else [0.0]
                warmups = args.warmups if method.startswith(("fed_cssl", "fed_mfr", "fed_scarf")) else [None]
                for mu in mus:
                    for w in warmups:
                        out = os.path.join(args.out_root, ds, f"lf{args.label_frac:g}",
                                           tag(method, mu, args.sigma, w, args.target_eps), f"seed_{seed}.json")
                        if not os.path.exists(out):
                            yield dict(dataset=ds, seed=seed, method=method, mu=mu, warmup=w,
                                       sigma=args.sigma, label_frac=args.label_frac, out=out,
                                       target_eps=args.target_eps, save_scores=args.save_scores)


def run(job):
    torch.set_num_threads(1)
    from fedcssl.data import build_clients
    from fedcssl.train import run_centralized, run_federated

    t0 = time.time()
    clients, train, test = build_clients(job["dataset"], job["seed"], label_frac=job["label_frac"])
    if job["method"] == "centralized":
        res = run_centralized(train, test, job["seed"])
    else:
        res = run_federated(job["method"], clients, test, job["seed"],
                            sigma=job["sigma"], mu=job["mu"], warmup=job["warmup"],
                            target_eps=job.get("target_eps"), return_scores=job.get("save_scores", False))
    res.update(dataset=job["dataset"], label_frac=job["label_frac"], runtime_s=time.time() - t0)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    scores, pred = res.pop("_scores", None), res.pop("_pred", None)
    if scores is not None:   # per-record test scores and the exact decisions (revision R1, Parts B and E)
        import numpy as np
        np.savez_compressed(job["out"].replace(".json", ".npz"), scores=scores, pred=pred)
    with open(job["out"], "w") as f:
        json.dump(res, f, indent=1)
    eps = f" eps={res['epsilon_worst']:.2f}" if "epsilon_worst" in res else ""
    return f"{job['out']}: f1={res['f1']:.4f} auc={res['auc']:.4f}{eps} ({res['runtime_s']:.0f}s)"


def parse_seeds(s):
    if "-" in s:
        a, b = map(int, s.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in s.split(",")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["edgeiiot"])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--seeds", type=parse_seeds, default=list(range(10)))
    p.add_argument("--label-frac", type=float, default=0.2)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--warmups", type=lambda s: [None if w == "none" else int(w) for w in s.split(",")],
                   default=[None], help="contrastive warm-up rounds for fed_cssl methods, e.g. none,5,10")
    p.add_argument("--target-eps", type=float, default=None,
                   help="calibrate sigma per run so the worst-case client reaches this epsilon (overrides --sigma)")
    p.add_argument("--save-scores", action="store_true", help="also write per-record test scores (.npz)")
    p.add_argument("--out-root", default="outputs")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    todo = list(jobs(args))
    print(f"{len(todo)} jobs")
    if args.dry_run:
        for j in todo:
            print(j["out"])
    else:
        with Pool(args.workers) as pool:
            for line in pool.imap_unordered(run, todo):
                print(line, flush=True)
