"""
Multi-seed label-scarcity analysis (addresses advisor/reviewer note that
Tables 18-19 were single-seed). Reuses the engine in run_label_scarcity.py,
running every (dataset, method, label fraction) across 5 seeds, reporting
mean +/- std. Results cached per (dataset, method, fraction, seed) -> resumable.

Usage: python run_label_scarcity_multiseed.py
"""
import os, json
import numpy as np

import run_label_scarcity as ls

SEEDS = [42, 123, 456, 789, 1000]
BASE_OUT = "outputs_label_scarcity_multiseed"
METRICS = ["f1", "fpr", "auc", "epsilon"]


def run_one(ds, cfg, method, frac, seed, device):
    out_dir = os.path.join(BASE_OUT, ds, method, f"frac_{frac:.2f}", f"seed_{seed}")
    rf = os.path.join(out_dir, "results.json")
    if os.path.exists(rf):
        with open(rf) as f:
            return json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    ls.SEED = seed  # engine reads module-global SEED in set_seed / RandomState
    print(f"  [RUN] {ds}/{method}/frac_{frac:.2f}/seed_{seed} ...", flush=True)
    res = ls.run_federated_label_scarcity(
        dataset_name=ds, method=method, label_frac=frac,
        data_dir=cfg["data_dir"], fed_dir=cfg["fed_dir"],
        num_clients=cfg["num_clients"], input_dim=cfg["input_dim"], device=device,
    )
    if res is not None:
        res["seed"] = seed
        with open(rf, "w") as f:
            json.dump(res, f, indent=2)
        print(f"       -> F1={res['f1']:.4f} eps={res.get('epsilon','--')}", flush=True)
    return res


def agg(results):
    out = {"n_seeds": len(results)}
    for k in METRICS:
        vals = np.array([r[k] for r in results if r.get(k) is not None], dtype=float)
        if len(vals):
            out[f"{k}_mean"] = float(vals.mean())
            out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def main():
    device = ls.get_device()
    os.makedirs(BASE_OUT, exist_ok=True)
    full = {}
    for ds in ["botiot", "toniot", "edgeiiot"]:
        cfg = ls.DATASET_CONFIGS[ds]
        print(f"\n########## {ds} ##########", flush=True)
        full[ds] = {}
        for method in ls.METHODS:
            full[ds][method] = {}
            for frac in ls.LABEL_FRACTIONS:
                runs = []
                for seed in SEEDS:
                    r = run_one(ds, cfg, method, frac, seed, device)
                    if r is not None:
                        runs.append(r)
                if runs:
                    full[ds][method][f"{frac:.2f}"] = agg(runs)
        with open(os.path.join(BASE_OUT, f"summary_{ds}.json"), "w") as f:
            json.dump(full[ds], f, indent=2)

    with open(os.path.join(BASE_OUT, "summary_all.json"), "w") as f:
        json.dump(full, f, indent=2)

    print("\n===== LABEL SCARCITY (F1 mean +/- std, 5 seeds) =====")
    for ds in full:
        print(f"\n{ds}:")
        print(f"  {'frac':<7}{'FedAvg+DP':<22}{'Fed-CSSL-DP':<22}")
        for frac in ls.LABEL_FRACTIONS:
            fk = f"{frac:.2f}"
            fa = full[ds].get("fedavg_dp", {}).get(fk, {})
            fc = full[ds].get("fed_cssl_dp", {}).get(fk, {})
            fa_s = f"{fa.get('f1_mean',0):.4f}+/-{fa.get('f1_std',0):.4f}" if fa else "--"
            fc_s = f"{fc.get('f1_mean',0):.4f}+/-{fc.get('f1_std',0):.4f}" if fc else "--"
            print(f"  {int(frac*100):<7}{fa_s:<22}{fc_s:<22}")


if __name__ == "__main__":
    main()
