"""Correction v1: old (leaky, archive/botiot_leaky/) versus corrected Bot-IoT results, per experiment
configuration (mean over the same seeds). Descriptive only.

    python experiments/botiot_old_vs_corrected.py   # writes reports/botiot_old_vs_corrected.{json,md}
"""
import glob
import json
import os

import numpy as np

OLD = "archive/botiot_leaky"
ROOTS = ["outputs", "outputs_public_confirm", "outputs_public_confirm_v2", "outputs_public_srcip", "outputs_public_srcip_v2",
         "outputs_probe", "results/machine_disjoint/runs"]
METRICS = ["auc", "f1", "precision", "recall", "fpr", "pr_auc", "epsilon_worst", "sigma"]


def configs(root):
    for f in glob.glob(f"{OLD}/{root}/**/*.json", recursive=True):
        if "_check" in f:
            continue
        yield os.path.dirname(os.path.relpath(f, OLD))


rows = []
for root in ROOTS:
    for cfg in sorted(set(configs(root))):
        old = {os.path.basename(f): json.load(open(f)) for f in glob.glob(f"{OLD}/{cfg}/*.json")}
        new = {os.path.basename(f): json.load(open(f)) for f in glob.glob(f"{cfg}/*.json")}
        common = sorted(set(old) & set(new))
        row = {"config": cfg, "n_old": len(old), "n_new": len(new), "n_paired": len(common)}
        for m in METRICS:
            o = [old[k][m] for k in common if isinstance(old[k].get(m), (int, float))]
            n = [new[k][m] for k in common if isinstance(new[k].get(m), (int, float))]
            if o and n and len(o) == len(n):
                row[m] = {"old": float(np.mean(o)), "new": float(np.mean(n)), "diff": float(np.mean(n) - np.mean(o))}
        rows.append(row)
json.dump(rows, open("reports/botiot_old_vs_corrected.json", "w"), indent=1)
L = ["# Bot-IoT: old (label leaked) vs corrected results", "",
     "Mean over the seeds present in both versions (machine-disjoint: splits regenerated, so seeds pair but test hosts may differ).", "",
     "| Configuration | Seeds | AUC old | AUC new | ΔAUC | F1 old | F1 new | ΔF1 | FPR old | FPR new |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    g = lambda m, k: f"{r[m][k]:.4f}" if m in r else "—"
    d = lambda m: f"{r[m]['diff']:+.4f}" if m in r else "—"
    L.append(f"| {r['config']} | {r['n_paired']} | {g('auc','old')} | {g('auc','new')} | {d('auc')} | {g('f1','old')} | {g('f1','new')} | {d('f1')} | {g('fpr','old')} | {g('fpr','new')} |")
missing = [r["config"] for r in rows if r["n_paired"] < r["n_old"]]
L += ["", f"Configurations with fewer corrected than old runs: {missing or 'none'}"]
open("reports/botiot_old_vs_corrected.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[-12:]))
