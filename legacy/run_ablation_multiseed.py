"""
Multi-seed ablation for Fed-CSSL-DP (addresses Reviewer 2's "single-seed
ablation that doesn't favor the proposed augmentation" concern).

Reuses the federated ablation engine in run_ablation.py, but runs every
contrastive variant across 5 seeds and reports mean +/- std, matching the
paper's main-results statistical standard. The no-CSSL (FedAvg+DP) baseline
is read from the existing multiseed outputs for the same seeds.

Results cached per (dataset, variant, seed) so the run is resumable.

Usage:
    python run_ablation_multiseed.py [--dataset botiot|toniot|both]
"""

import os, json, argparse
import numpy as np
from scipy import stats

import run_ablation as ab

SEEDS = [42, 123, 456, 789, 1000]
CSSL_VARIANTS = ["noise_only", "mask_only", "full"]   # no_cssl read from multiseed
BASE_OUT = "outputs_ablation_multiseed"
METRICS = ["f1", "fpr", "auc", "epsilon"]


def run_one(ds, cfg, variant, seed, device):
    """Run (or load cached) one variant at one seed."""
    out_dir = os.path.join(BASE_OUT, ds, variant, f"seed_{seed}")
    result_f = os.path.join(out_dir, "results.json")
    if os.path.exists(result_f):
        with open(result_f) as f:
            return json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    ab.SEED = seed                      # engine reads module-global SEED in set_seed
    aug_cfg = ab.VARIANTS[variant]
    print(f"  [RUN] {ds}/{variant}/seed_{seed} ...", flush=True)
    res = ab.run_federated_ablation(
        dataset_name=ds, aug_cfg=aug_cfg,
        data_dir=cfg["data_dir"], fed_dir=cfg["fed_dir"],
        num_clients=cfg["num_clients"], input_dim=cfg["input_dim"],
        device=device,
    )
    if res is not None:
        res["seed"] = seed
        with open(result_f, "w") as f:
            json.dump(res, f, indent=2)
        print(f"       -> F1={res['f1']:.4f} eps={res.get('epsilon','--')}", flush=True)
    return res


def load_no_cssl(ds, seed):
    src = os.path.join(ab.MULTISEED_BASE, ds, "fedavg_dp", f"seed_{seed}", "results.json")
    if os.path.exists(src):
        with open(src) as f:
            return json.load(f)
    print(f"  [WARN] missing no_cssl baseline: {src}")
    return None


def agg(per_seed_results):
    out = {"n_seeds": len(per_seed_results), "seeds": [r.get("seed") for r in per_seed_results]}
    for k in METRICS:
        vals = np.array([r[k] for r in per_seed_results if r.get(k) is not None], dtype=float)
        if len(vals):
            out[f"{k}_mean"] = float(vals.mean())
            out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            out[f"{k}_vals"] = vals.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["botiot", "toniot", "edgeiiot", "both", "all"], default="all")
    args = ap.parse_args()
    datasets = (["botiot", "toniot", "edgeiiot"] if args.dataset in ("both", "all")
                else [args.dataset])
    device = ab.get_device()
    os.makedirs(BASE_OUT, exist_ok=True)

    full_summary = {}
    for ds in datasets:
        cfg = ab.DATASET_CONFIGS[ds]
        print(f"\n########## DATASET {ds} ##########")
        raw = {v: [] for v in ["no_cssl"] + CSSL_VARIANTS}

        for seed in SEEDS:
            nc = load_no_cssl(ds, seed)
            if nc is not None:
                nc["seed"] = seed
                raw["no_cssl"].append(nc)
            for v in CSSL_VARIANTS:
                r = run_one(ds, cfg, v, seed, device)
                if r is not None:
                    raw[v].append(r)

        summary = {v: agg(lst) for v, lst in raw.items() if lst}

        # paired t-test: full vs each other CSSL variant (per-seed paired)
        tests = {}
        if "full" in summary:
            full_f1 = {r["seed"]: r["f1"] for r in raw["full"]}
            for v in ["no_cssl", "noise_only", "mask_only"]:
                other = {r["seed"]: r["f1"] for r in raw.get(v, [])}
                common = sorted(set(full_f1) & set(other))
                if len(common) >= 2:
                    a = np.array([full_f1[s] for s in common])
                    b = np.array([other[s] for s in common])
                    t, p = stats.ttest_rel(a, b)
                    tests[f"full_vs_{v}"] = {
                        "mean_diff_full_minus_other": float((a - b).mean()),
                        "t": float(t), "p_value": float(p), "n": len(common),
                    }
        summary["_paired_ttests_f1"] = tests
        full_summary[ds] = summary

        with open(os.path.join(BASE_OUT, f"summary_{ds}.json"), "w") as f:
            json.dump(summary, f, indent=2)

    with open(os.path.join(BASE_OUT, "summary_all.json"), "w") as f:
        json.dump(full_summary, f, indent=2)

    # print table
    print("\n===== MULTI-SEED ABLATION (F1 mean +/- std over 5 seeds) =====")
    print(f"{'dataset':<9}{'variant':<13}{'F1':<20}{'FPR':<18}{'eps':<10}")
    for ds, summary in full_summary.items():
        for v in ["no_cssl", "noise_only", "mask_only", "full"]:
            m = summary.get(v)
            if not m:
                continue
            print(f"{ds:<9}{v:<13}"
                  f"{m['f1_mean']:.4f}+/-{m['f1_std']:.4f}     "
                  f"{m.get('fpr_mean',0):.4f}+/-{m.get('fpr_std',0):.4f}   "
                  f"{m.get('epsilon_mean',0):.2f}")
        print("  paired t-tests (full - other, F1):")
        for name, t in summary.get("_paired_ttests_f1", {}).items():
            sig = "*" if t["p_value"] < 0.05 else " "
            print(f"    {name:<22} diff={t['mean_diff_full_minus_other']:+.4f}  "
                  f"p={t['p_value']:.3f}{sig}")


if __name__ == "__main__":
    main()
