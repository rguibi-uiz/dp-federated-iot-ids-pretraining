"""Aggregate outputs/<dataset>/lf<f>/<tag>/seed_*.json into one statistics report.

Every table uses the same conventions: sample std (ddof=1), 95% t-intervals, and
paired comparisons against a reference method over the seeds both methods share
(paired t-test, Wilcoxon signed-rank, mean difference with 95% CI, Cohen's d_z).
Wording rule: a non-significant test means "no significant difference detected".

    python summarize.py --label-frac 0.2 --ref fed_cssl_dp_s1
"""

import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

METRICS = ["f1", "auc", "fpr"]


def load(dataset, lf):
    runs = {}
    for f in glob.glob(f"outputs/{dataset}/lf{lf:g}/*/seed_*.json"):
        t = f.split("/")[3]
        r = json.load(open(f))
        runs.setdefault(t, {})[r["seed"]] = r
    return runs


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.std(ddof=1)), float(h)


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    if len(d) < 2 or np.allclose(d, 0):
        return {"n": len(d), "diff": float(d.mean()) if len(d) else float("nan")}
    m, sd, h = ci(d)
    return {"n": len(d), "diff": m, "ci95": h, "p_t": float(stats.ttest_rel(list(a[s] for s in seeds),
                                                                            list(b[s] for s in seeds)).pvalue),
            "p_wilcoxon": float(stats.wilcoxon(d).pvalue), "d_z": m / sd if sd > 0 else float("inf")}


def report(dataset, lf, ref):
    runs = load(dataset, lf)
    if not runs:
        return "", {}
    out = {}
    lines = [f"\n## {dataset} (label fraction {lf:g})\n",
             "| Method | n | F1 mean ± sd [95% CI] | AUC mean ± sd | FPR mean ± sd | ε worst RDP / PRV |",
             "|---|---|---|---|---|---|"]
    for t in sorted(runs):
        rs = runs[t]
        row = {m: ci([r[m] for r in rs.values()]) for m in METRICS}
        eps = [r["epsilon_worst"] for r in rs.values() if "epsilon_worst" in r]
        prv = [r["epsilon_worst_prv"] for r in rs.values() if "epsilon_worst_prv" in r]
        e = f"{np.mean(eps):.2f} / {np.mean(prv):.2f}" if eps else "—"
        f1, auc, fpr = row["f1"], row["auc"], row["fpr"]
        lines.append(f"| {t} | {len(rs)} | {f1[0]:.4f} ± {f1[1]:.4f} [±{f1[2]:.4f}] | "
                     f"{auc[0]:.4f} ± {auc[1]:.4f} | {fpr[0]:.4f} ± {fpr[1]:.4f} | {e} |")
        out[t] = {"n": len(rs), **{m: dict(zip(("mean", "sd", "ci95"), row[m])) for m in METRICS},
                  "eps_worst_rdp": float(np.mean(eps)) if eps else None}
    if ref in runs:
        lines += [f"\nPaired differences, {ref} minus method (F1 and AUC):\n",
                  "| Method | n | ΔF1 [95% CI] | p (t / Wilcoxon) | d_z | ΔAUC [95% CI] | p (t / Wilcoxon) |",
                  "|---|---|---|---|---|---|---|"]
        for t in sorted(runs):
            if t == ref:
                continue
            pf = paired({s: r["f1"] for s, r in runs[ref].items()}, {s: r["f1"] for s, r in runs[t].items()})
            pa = paired({s: r["auc"] for s, r in runs[ref].items()}, {s: r["auc"] for s, r in runs[t].items()})
            out[t]["vs_ref"] = {"f1": pf, "auc": pa}
            if "p_t" not in pf:
                lines.append(f"| {t} | {pf['n']} | {pf['diff']:+.4f} | — | — | — | — |")
                continue
            lines.append(f"| {t} | {pf['n']} | {pf['diff']:+.4f} [±{pf['ci95']:.4f}] | "
                         f"{pf['p_t']:.3f} / {pf['p_wilcoxon']:.3f} | {pf['d_z']:+.2f} | "
                         f"{pa['diff']:+.4f} [±{pa['ci95']:.4f}] | {pa['p_t']:.3f} / {pa['p_wilcoxon']:.3f} |")
    return "\n".join(lines), out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["edgeiiot", "toniot", "botiot"])
    p.add_argument("--label-frac", type=float, default=0.2)
    p.add_argument("--ref", default="fed_cssl_dp_s1")
    args = p.parse_args()
    md, js = [f"# Results summary (label fraction {args.label_frac:g})"], {}
    for ds in args.datasets:
        text, data = report(ds, args.label_frac, args.ref)
        md.append(text)
        js[ds] = data
    os.makedirs("reports", exist_ok=True)
    stem = f"reports/summary_lf{args.label_frac:g}"
    open(stem + ".md", "w").write("\n".join(md) + "\n")
    json.dump(js, open(stem + ".json", "w"), indent=1)
    print("\n".join(md))
