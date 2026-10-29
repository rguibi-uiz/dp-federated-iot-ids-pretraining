"""Re-execute selected stored runs with the current code and compare to the stored results.

    python scripts/reproduce_check.py
Writes reports/reproduction_check.json.
"""

import json
import sys
from multiprocessing import Pool

sys.path.insert(0, ".")
TOL = 1e-6
METRICS = ["f1", "auc", "fpr", "epsilon_worst", "epsilon_worst_prv", "sigma"]

CASES = [
    # (stored file, kind, kwargs)
    ("outputs/edgeiiot/lf0.2/fed_cssl_dp_s1/seed_0.json", "grid",
     dict(dataset="edgeiiot", seed=0, method="fed_cssl_dp", label_frac=0.2, sigma=1.0)),
    ("outputs/toniot/lf0.05/fed_cssl_dp_w5_s1/seed_100.json", "grid",
     dict(dataset="toniot", seed=100, method="fed_cssl_dp", label_frac=0.05, sigma=1.0, warmup=5)),
    ("outputs_public_confirm/toniot_rand0.05/scratch_eps3/seed_200.json", "public",
     dict(dataset="toniot", seed=200, frac=0.05, mode="random", method="scratch", target=3.0)),
    ("outputs_public_srcip/edgeiiot/pub_sup_eps3/seed_300.json", "public",
     dict(dataset="edgeiiot", seed=300, frac=0.2, mode="srcip", method="pub_sup", target=3.0)),
    # Correction v1: one corrected Bot-IoT run of each kind
    ("outputs/botiot/lf0.05/fed_cssl_dp_w5_s1/seed_100.json", "grid",
     dict(dataset="botiot", seed=100, method="fed_cssl_dp", label_frac=0.05, sigma=1.0, warmup=5)),
    ("outputs_public_srcip/botiot/pub_sup_eps3/seed_300.json", "public",
     dict(dataset="botiot", seed=300, frac=0.2, mode="srcip", method="pub_sup", target=3.0)),
]


def run(case):
    import torch
    torch.set_num_threads(1)
    from fedcssl.data import build_clients
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import run_federated
    path, kind, k = case
    if kind == "grid":
        clients, _, test = build_clients(k["dataset"], k["seed"], label_frac=k["label_frac"])
        res = run_federated(k["method"], clients, test, k["seed"], sigma=k["sigma"], warmup=k.get("warmup"))
    else:
        clients, public, test = build_public_private(k["dataset"], k["seed"], public_frac=k["frac"],
                                                     mode=k["mode"], preprocess="legacy")
        init = pretrain_public(public, "sup", k["seed"]) if k["method"] == "pub_sup" else None
        res = run_federated("fedavg_dp", clients, test, k["seed"], init_state=init, target_eps=k["target"])
    stored = json.load(open(path))
    diffs = {m: abs(res[m] - stored[m]) for m in METRICS if m in stored and stored[m] is not None and m in res}
    return {"path": path, "max_abs_diff": max(diffs.values()), "diffs": diffs,
            "status": "REPRODUCED" if max(diffs.values()) <= TOL else "MISMATCH"}


if __name__ == "__main__":
    with Pool(len(CASES)) as pool:
        out = pool.map(run, CASES)
    json.dump({"tolerance": TOL, "cases": out}, open("reports/reproduction_check.json", "w"), indent=1)
    for r in out:
        print(r["status"], r["path"], f"max|diff|={r['max_abs_diff']:.2e}")
