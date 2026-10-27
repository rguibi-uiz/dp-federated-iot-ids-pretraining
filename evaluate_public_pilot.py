"""Apply the decision rule of reports/PREDECLARED_public_pilot.md.

Writes reports/public_pilot_decision.md and prints it.
"""

import json

import numpy as np
from scipy import stats

from evaluate_followup import holm

DATASETS = ["edgeiiot", "toniot"]
SEEDS = range(5)
TARGETS = [3, 8]


def values(ds, name, metric):
    return np.array([json.load(open(f"outputs_public/{ds}/{name}/seed_{s}.json"))[metric] for s in SEEDS])


def describe(ds, name):
    f1, auc = values(ds, name, "f1"), values(ds, name, "auc")
    try:
        eps = values(ds, name, "epsilon_worst").mean()
        prv = values(ds, name, "epsilon_worst_prv").mean()
        sig = values(ds, name, "sigma").mean()
        e = f"{eps:.2f} / {prv:.2f} (σ≈{sig:.2f})"
    except KeyError:
        e = "—"
    return f"| {ds} | {name} | {f1.mean():.4f} ± {f1.std(ddof=1):.4f} | {auc.mean():.4f} ± {auc.std(ddof=1):.4f} | {e} |"


def paired(ds, a, b, metric):
    x, y = values(ds, a, metric), values(ds, b, metric)
    d = x - y
    return float(d.mean()), float(stats.ttest_rel(x, y).pvalue)


def main():
    lines = ["# Public-pretraining pilot (5 seeds)\n",
             "| Dataset | Method | F1 mean ± sd | AUC mean ± sd | ε worst RDP / PRV |", "|---|---|---|---|---|"]
    for ds in DATASETS:
        for t in TARGETS:
            for m in ("scratch", "pub_cssl", "pub_sup"):
                lines.append(describe(ds, f"{m}_eps{t}"))
        lines.append(describe(ds, "fedavg"))

    lines += ["\n## Paired differences vs scratch (descriptive except the primary row)\n",
              "| Dataset | ε | Comparison | ΔF1 (p) | ΔAUC (p) |", "|---|---|---|---|---|"]
    for ds in DATASETS:
        for t in TARGETS:
            for m in ("pub_cssl", "pub_sup"):
                df, pf = paired(ds, f"{m}_eps{t}", f"scratch_eps{t}", "f1")
                da, pa = paired(ds, f"{m}_eps{t}", f"scratch_eps{t}", "auc")
                lines.append(f"| {ds} | {t} | {m} − scratch | {df:+.4f} ({pf:.4f}) | {da:+.4f} ({pa:.4f}) |")

    primary = [(ds, *paired(ds, "pub_cssl_eps8", "scratch_eps8", "auc")) for ds in DATASETS]
    adj = holm(np.array([p for _, _, p in primary]))
    lines += ["\n## Primary test: pub_cssl − scratch, AUC, ε = 8 (Holm over 2 datasets)\n",
              "| Dataset | ΔAUC | p | p (Holm) |", "|---|---|---|---|"]
    passed = True
    for (ds, d, p), pa in zip(primary, adj):
        lines.append(f"| {ds} | {d:+.4f} | {p:.4f} | {pa:.4f} |")
        passed &= d > 0 and pa < 0.05
    lines.append(f"\n**Verdict: {'PASS' if passed else 'FAIL'}** (rule: significant positive ΔAUC on both datasets).\n")
    text = "\n".join(lines)
    open("reports/public_pilot_decision.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
