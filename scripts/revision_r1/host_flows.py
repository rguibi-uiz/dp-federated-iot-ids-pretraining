"""Revision R1, Part G (R1.5): training flows per source host, per client, and the implied group-privacy guarantee.
Setup A: labeled pools (label fraction 0.2, seeds 0-9). Setup B: private clients of the random 5% public setting
(seeds 200-209). Source-host ids (g_train) are kept for audit only and are not model features.

    python scripts/revision_r1/host_flows.py   -> reports/revision_r1/host_flows.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from fedcssl.data import dirichlet_partition, split_indices  # noqa: E402
from fedcssl.public import split_public_private  # noqa: E402


def group_eps(k, eps, delta=1e-5):
    """Group privacy for a group of k records: (k*eps, k*exp((k-1)*eps)*delta)."""
    return k * eps, k * np.exp(min((k - 1) * eps, 700)) * delta


def main():
    out = {}
    for ds in ("edgeiiot", "toniot", "botiot"):
        y = np.load(f"data_clean/{ds}/y_train.npy")
        g = np.load(f"data_clean/{ds}/g_train.npy", allow_pickle=True)
        maxima, medians, hosts = [], [], []
        for seed in range(10):                                           # setup A labeled pools
            for lab, _ in split_indices(y, seed):
                _, c = np.unique(g[lab], return_counts=True)
                maxima.append(int(c.max())); medians.append(float(np.median(c))); hosts.append(len(c))
        A = dict(max_flows_per_host_median_over_clients=float(np.median(maxima)), max_flows_per_host_max=int(max(maxima)),
                 median_flows_per_host=float(np.median(medians)), hosts_per_client_median=float(np.median(hosts)))
        maxima, medians, hosts = [], [], []
        for seed in range(200, 210):                                      # setup B private clients
            rng = np.random.default_rng(seed)
            _, priv = split_public_private(ds, y, rng, 0.05, "random")
            for p in dirichlet_partition(y[priv], 10, 0.5, rng):
                _, c = np.unique(g[priv][p], return_counts=True)
                maxima.append(int(c.max())); medians.append(float(np.median(c))); hosts.append(len(c))
        B = dict(max_flows_per_host_median_over_clients=float(np.median(maxima)), max_flows_per_host_max=int(max(maxima)),
                 median_flows_per_host=float(np.median(medians)), hosts_per_client_median=float(np.median(hosts)))
        _, call = np.unique(g, return_counts=True)
        out[ds] = dict(training_hosts=int(len(call)), flows_per_host_all=dict(median=float(np.median(call)),
                       p90=float(np.percentile(call, 90)), max=int(call.max())), setupA=A, setupB=B)
    # host count k at which the group guarantee becomes vacuous (k*eps > 50 or delta_k > 1) at eps = 3 and 8
    out["group_privacy"] = {f"eps{e}": {f"k={k}": dict(zip(("eps", "delta"), map(float, group_eps(k, e))))
                                        for k in (2, 5, 10, 100)} for e in (3, 8)}
    os.makedirs("reports/revision_r1", exist_ok=True)
    json.dump(out, open("reports/revision_r1/host_flows.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "group_privacy"}, indent=1))
    print(json.dumps(out["group_privacy"]["eps3"], indent=0))


if __name__ == "__main__":
    main()
