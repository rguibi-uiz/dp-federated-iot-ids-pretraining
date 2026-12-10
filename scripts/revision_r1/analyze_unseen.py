"""Revision R1, Part F2 (R2.7): the pre-declared unseen-host analysis repeated with 10 seeds per outer split
(500-509) next to the original 5 (500-504), without overwriting results/machine_disjoint/summary.json.
Writes reports/revision_r1/unseen_seeds.json"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments", "machine_disjoint"))
os.chdir(ROOT)
import analyze as A  # noqa: E402

runs = A.load()
man = json.load(open(A.MANIFEST))["datasets"]
out = {}
for label, seeds in (("5_seeds", list(range(500, 505))), ("10_seeds", list(range(500, 510)))):
    for ds, d in man.items():
        splits = [s["k"] for s in d["splits"]]
        comp = A.comparisons(runs, ds, splits, seeds)
        out.setdefault(label, {})[ds] = {
            "comparisons": {k: {kk: v[kk] for kk in ("split_means", "mean_over_splits", "decision", "seed_level_range")}
                            for k, v in comp.items()},
            "outcome_eps3": A.outcome(comp["eps3/delta_init"]["decision"], comp["eps3/delta_private"]["decision"]),
            "outcome_eps8": A.outcome(comp["eps8/delta_init"]["decision"], comp["eps8/delta_private"]["decision"]),
            "auc_means": {f"split{k}/{m}": float(sum(runs[(ds, k, m, s)]["auc"] for s in seeds) / len(seeds))
                          for k in splits for m in A.METHODS}}
json.dump(out, open("reports/revision_r1/unseen_seeds.json", "w"), indent=1)
for label in out:
    for ds in out[label]:
        c = out[label][ds]["comparisons"]
        print(label, ds, out[label][ds]["outcome_eps3"], "|", out[label][ds]["outcome_eps8"])
        for k in ("eps3/delta_init", "eps3/delta_private", "eps8/delta_init", "eps8/delta_private"):
            print("   ", k, [round(x, 3) for x in c[k]["split_means"]], c[k]["decision"])
