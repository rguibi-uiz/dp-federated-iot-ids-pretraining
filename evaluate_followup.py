"""Apply the decision rule of reports/PREDECLARED_followup.md.

Writes reports/followup_decision.md and prints it.
"""

import json
import os

import numpy as np
from scipy import stats

DATASETS = ["edgeiiot", "toniot", "botiot"]
REF = "fedavg_dp_s1"
# (variant, label fraction) pairs in the pre-declared family
FAMILY = ([("fed_cssl_dp_s1", lf) for lf in (0.05, 0.1)] +
          [(f"fed_cssl_dp_w{w}_s1", lf) for w in (5, 10) for lf in (0.05, 0.1, 0.2)])
METRICS = ["f1", "auc"]
SEEDS = range(10)


def values(ds, lf, tag, metric):
    path = f"outputs/{ds}/lf{lf:g}/{tag}/seed_{{}}.json"
    return np.array([json.load(open(path.format(s)))[metric] for s in SEEDS])


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    rows = []
    for variant, lf in FAMILY:
        for ds in DATASETS:
            for m in METRICS:
                a, b = values(ds, lf, variant, m), values(ds, lf, REF, m)
                d = a - b
                rows.append({"variant": variant, "lf": lf, "dataset": ds, "metric": m,
                             "diff": float(d.mean()), "p": float(stats.ttest_rel(a, b).pvalue),
                             "ref_mean": float(b.mean()), "var_mean": float(a.mean())})
    for r, p in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = float(p)
        r["sig"] = "gain" if p < 0.05 and r["diff"] > 0 else "loss" if p < 0.05 else "n.s."

    lines = ["# Follow-up decision (pre-declared rule, Holm over "
             f"{len(rows)} paired comparisons vs {REF})\n",
             "| Variant | Label frac | Dataset | Metric | Variant | FedAvg+DP | Δ | p | p (Holm) | Result |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['lf']:g} | {r['dataset']} | {r['metric']} | {r['var_mean']:.4f} | "
                     f"{r['ref_mean']:.4f} | {r['diff']:+.4f} | {r['p']:.4f} | {r['p_holm']:.4f} | {r['sig']} |")

    verdicts = []
    for variant, lf in FAMILY:
        good = 0
        for ds in DATASETS:
            sel = {r["metric"]: r["sig"] for r in rows if (r["variant"], r["lf"], r["dataset"]) == (variant, lf, ds)}
            if "gain" in sel.values() and "loss" not in sel.values():
                good += 1
        verdicts.append((variant, lf, good))
    lines += ["\n## Rule check (real gain needs ≥ 2 of 3 datasets)\n",
              "| Variant | Label frac | Datasets with a clean gain |", "|---|---|---|"]
    lines += [f"| {v} | {lf:g} | {g}/3 |" for v, lf, g in verdicts]
    passed = [(v, lf) for v, lf, g in verdicts if g >= 2]
    lines.append("\n**Verdict:** " + (f"real gain for {passed}" if passed else
                                      "no variant meets the rule: no real gain from contrastive pretraining."))
    text = "\n".join(lines) + "\n"
    os.makedirs("reports", exist_ok=True)
    open("reports/followup_decision.md", "w").write(text)
    json.dump(rows, open("reports/followup_decision.json", "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
