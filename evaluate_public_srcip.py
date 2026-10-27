"""Apply the decision rule of reports/PREDECLARED_public_srcip.md.

Writes reports/public_srcip_decision.md and prints it.
"""

import json

import numpy as np
from scipy import stats

from evaluate_followup import holm
from run_public_srcip import DATASETS, SEEDS

TARGETS = [3, 8]


def values(ds, name, metric):
    return np.array([json.load(open(f"outputs_public_srcip/{ds}/{name}/seed_{s}.json"))[metric] for s in SEEDS])


def paired(ds, a, b, metric="auc"):
    x, y = values(ds, a, metric), values(ds, b, metric)
    d = x - y
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"diff": float(d.mean()), "ci95": float(h), "p": float(stats.ttest_rel(x, y).pvalue)}


def fmt(v):
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"


def main():
    lines = ["# Public data from other machines + private federated DP (seeds 300–309, n = 10)\n",
             "| Dataset | public only | scratch DP ε=3 | pub_sup DP ε=3 | scratch DP ε=8 | pub_sup DP ε=8 | non-private |",
             "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        cells = [fmt(values(ds, n, "auc")) for n in
                 ("public_only", "scratch_eps3", "pub_sup_eps3", "scratch_eps8", "pub_sup_eps8", "fedavg")]
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    lines.append("\n(AUC, mean ± sd. F1 is in the per-run JSON files.)")

    family = [(ds, t, ref, paired(ds, f"pub_sup_eps{t}", ref if ref == "public_only" else f"scratch_eps{t}"))
              for ds in DATASETS for t in TARGETS for ref in ("public_only", "scratch")]
    adj = holm(np.array([r["p"] for *_, r in family]))
    lines += ["\n## Primary family: pub_sup (DP) minus reference, ΔAUC (Holm over 12)\n",
              "| Dataset | ε | Reference | ΔAUC [95% CI] | p | p (Holm) | Result |", "|---|---|---|---|---|---|---|"]
    sig = {}
    for (ds, t, ref, r), pa in zip(family, adj):
        res = "gain" if r["diff"] > 0 and pa < 0.05 else "loss" if pa < 0.05 else "n.s."
        sig[(ds, t, ref)] = res
        lines.append(f"| {ds} | {t} | {ref} | {r['diff']:+.4f} [±{r['ci95']:.4f}] | {r['p']:.4g} | {pa:.4g} | {res} |")

    wins = [ds for ds in DATASETS if sig[(ds, 3, "public_only")] == "gain" and sig[(ds, 3, "scratch")] == "gain"]
    verdict = "CONFIRMED" if len(wins) >= 2 else "NOT CONFIRMED"
    lines.append(f"\nDatasets where pub_sup DP (ε = 3) beats BOTH public-only and scratch: {wins or 'none'} "
                 f"→ **{verdict}** (rule: ≥ 2 of 3).\n")
    text = "\n".join(lines)
    open("reports/public_srcip_decision.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
