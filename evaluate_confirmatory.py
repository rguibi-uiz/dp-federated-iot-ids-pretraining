"""Apply the decision rule of reports/PREDECLARED_confirmatory.md.

Writes reports/confirmatory_decision.md and prints it.
"""

import json

import numpy as np
from scipy import stats

from evaluate_followup import holm

DATASETS = ["edgeiiot", "toniot", "botiot"]
LF, SEEDS = 0.05, range(100, 130)
VARIANT, REF = "fed_cssl_dp_w5_s1", "fedavg_dp_s1"


def values(ds, tag, metric):
    return np.array([json.load(open(f"outputs/{ds}/lf{LF:g}/{tag}/seed_{s}.json"))[metric] for s in SEEDS])


def test(metric):
    rows = []
    for ds in DATASETS:
        a, b = values(ds, VARIANT, metric), values(ds, REF, metric)
        d = a - b
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        rows.append({"dataset": ds, "metric": metric, "variant": float(a.mean()), "ref": float(b.mean()),
                     "diff": float(d.mean()), "ci95": float(h), "d_z": float(d.mean() / d.std(ddof=1)),
                     "p": float(stats.ttest_rel(a, b).pvalue), "p_wilcoxon": float(stats.wilcoxon(d).pvalue)})
    for r, p in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = float(p)
    return rows


def main():
    f1, auc = test("f1"), test("auc")
    lines = [f"# Confirmatory test: {VARIANT} vs {REF}, label fraction {LF:g}, seeds 100–129 (n = 30)\n",
             "| Dataset | Metric | Warm-up 5 | FedAvg+DP | Δ [95% CI] | d_z | p (t) | p (Holm) | p (Wilcoxon) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in f1 + auc:
        lines.append(f"| {r['dataset']} | {r['metric']} | {r['variant']:.4f} | {r['ref']:.4f} | "
                     f"{r['diff']:+.4f} [±{r['ci95']:.4f}] | {r['d_z']:+.2f} | {r['p']:.4f} | "
                     f"{r['p_holm']:.4f} | {r['p_wilcoxon']:.4f} |")
    wins = [r["dataset"] for r in f1 if r["diff"] > 0 and r["p_holm"] < 0.05]
    losses = {r["dataset"] for r in auc if r["diff"] < 0 and r["p_holm"] < 0.05}
    clean = [d for d in wins if d not in losses]
    verdict = "CONFIRMED" if len(clean) >= 2 else "NOT CONFIRMED"
    lines += [f"\nSignificant F1 gains (Holm): {wins or 'none'}; significant AUC losses (Holm): "
              f"{sorted(losses) or 'none'}.", f"\n**Verdict: {verdict}** "
              f"({len(clean)}/3 datasets with a clean F1 gain; rule needs ≥ 2).\n"]
    text = "\n".join(lines)
    open("reports/confirmatory_decision.md", "w").write(text)
    json.dump(f1 + auc, open("reports/confirmatory_decision.json", "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
