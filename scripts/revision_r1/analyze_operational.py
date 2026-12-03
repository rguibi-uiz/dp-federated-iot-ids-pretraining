"""Revision R1, Part B1 (R1.3, R2.6, R2.8): Table 13 with thresholds calibrated on the calibration half V and all
metrics on the evaluation half T; alarm load. Sources: the re-executed Table 13 runs (float32 scores, exact
decisions) and the unseen-host runs.

    python scripts/revision_r1/analyze_operational.py
Writes reports/revision_r1/operational_calibrated.json and .md
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "revision_r1"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "machine_disjoint"))
os.chdir(ROOT)
import stats as S  # noqa: E402
from scripts.regenerate_table10 import METHODS, OUT, SETTINGS  # noqa: E402

LABEL = {"scratch_eps3": "DP scratch", "pub_sup_eps3": "Public + DP", "public_only": "Public only", "fedavg": "Non-private"}
VOLUMES = (1e4, 1e5, 1e6)


def evaluate_run(s, pred05, y, V, T):
    out = {"auc_T": None}
    from sklearn.metrics import roc_auc_score
    out["auc_T"] = float(roc_auc_score(y[T], s[T]))
    rules = {"0.5": pred05, "F": (s >= S.threshold_f1(s[V], y[V])).astype(int),
             "P": (s >= S.threshold_fpr(s[V], y[V])).astype(int)}
    for name, pred in rules.items():
        r = S.rates(y[T], pred[T])
        out[name] = r
    out["thr_F"] = S.threshold_f1(s[V], y[V])
    out["thr_P"] = S.threshold_fpr(s[V], y[V])
    return out


def summarize(per):
    res = {"auc_T": float(np.mean([p["auc_T"] for p in per]))}
    for rule in ("0.5", "F", "P"):
        m = lambda k: float(np.mean([p[rule][k] for p in per]))
        res[rule] = {k: m(k) for k in ("precision", "recall", "f1", "fpr", "prec_at_1pct", "prec_at_01pct")}
        res[rule]["alarms_per_day"] = {f"{int(v):d}": res[rule]["fpr"] * v for v in VOLUMES}
        res[rule]["degenerate"] = int(sum(p[rule]["fpr"] >= 0.99 for p in per))
    return res


def main():
    table = []
    for root, setting, _, _, seeds in SETTINGS:
        ds = setting.split("_")[0]
        y = np.load(f"data_clean/{ds}/y_test.npy")
        V, T = S.halves(ds)
        for m in METHODS:
            per = []
            for k in seeds:
                d = f"{OUT}/{root}/{setting}/{m}/seed_{k}"
                per.append(evaluate_run(np.load(d + "_scores32.npy"), np.load(d + "_pred.npy"), y, V, T))
            table.append(dict(source=root, setting=setting, method=LABEL[m], n=len(per), **summarize(per)))
    # unseen-host evaluation (TON-IoT and Bot-IoT, all outer splits, epsilon = 3, seeds 500-504)
    from split import MANIFEST, load_pooled, partition_indices
    man = json.load(open(MANIFEST))["datasets"]
    for ds, d in man.items():
        _, yall, g, _ = load_pooled(ds)
        for sp in d["splits"]:
            y = yall[partition_indices(g, sp)["test"]]
            V, T = S.halves(f"md_{ds}_split{sp['k']}")
            for m in METHODS:
                per = []
                for k in range(500, 505):
                    z = np.load(f"results/machine_disjoint/runs/{ds}/split{sp['k']}/{m}/seed_{k}.npz")
                    per.append(evaluate_run(z["scores"].astype(np.float32), z["pred"], y, V, T))
                table.append(dict(source="machine_disjoint", setting=f"{ds}_split{sp['k']}", method=LABEL[m], n=len(per),
                                  **summarize(per)))
    os.makedirs("reports/revision_r1", exist_ok=True)
    json.dump(table, open("reports/revision_r1/operational_calibrated.json", "w"), indent=1)
    lines = ["# Operational metrics on the evaluation half T, thresholds from the calibration half V (ε = 3)\n",
             "Rules: 0.5 = fixed argmax; F = max F1 on V; P = FPR ≤ 1% on V. Prec@1% / @0.1%: precision at a simulated "
             "attack prevalence of 1% / 0.1% from TPR and FPR on T. Alarms/day: false alarms per 10^5 benign flows.\n",
             "| Source | Setting | Model | AUC(T) | Rule | Prec | Recall | F1 | FPR | Prec@1% | Prec@0.1% | FA/day @1e5 | Degen |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        for rule in ("0.5", "F", "P"):
            x = r[rule]
            lines.append(f"| {r['source']} | {r['setting']} | {r['method']} | {r['auc_T']:.4f} | {rule} | {x['precision']:.3f} | "
                         f"{x['recall']:.3f} | {x['f1']:.3f} | {x['fpr']:.4f} | {x['prec_at_1pct']:.3f} | {x['prec_at_01pct']:.3f} | "
                         f"{x['alarms_per_day']['100000']:.0f} | {x['degenerate']} |")
    open("reports/revision_r1/operational_calibrated.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))
    for l in lines[4:]:
        if "random" in l or "rand0.05" in l:
            print(l)


if __name__ == "__main__":
    main()
