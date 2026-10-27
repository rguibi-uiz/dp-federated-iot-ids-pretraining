"""Apply the decision rule of reports/PREDECLARED_public_confirmatory.md.

Writes reports/public_confirmatory_decision.md and prints it.
"""

import json
import sys

import numpy as np
from scipy import stats

from evaluate_followup import holm
from run_public_confirm import SEEDS, SETTINGS

TARGETS = [3, 8]
# Default: the original pre-declared run. "v2": the corrected re-execution (public-only preprocessing),
# evaluated with the same rule (reports/PLAN_2026-10-27_audit_corrections.md).
V2 = len(sys.argv) > 1 and sys.argv[1] == "v2"
ROOT = "outputs_public_confirm_v2" if V2 else "outputs_public_confirm"
REPORT = "public_confirmatory_decision_v2" if V2 else "public_confirmatory_decision"


def values(setting, name, metric):
    return np.array([json.load(open(f"{ROOT}/{setting}/{name}/seed_{s}.json"))[metric]
                     for s in SEEDS])


def paired(setting, a, b, metric):
    x, y = values(setting, a, metric), values(setting, b, metric)
    d = x - y
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"diff": float(d.mean()), "ci95": float(h), "p": float(stats.ttest_rel(x, y).pvalue)}


def main():
    lines = ["# Confirmatory test: public supervised pretraining (seeds 200–209, n = 10)\n",
             "| Setting | ε | scratch AUC | pub_sup AUC | non-private AUC | scratch F1 | pub_sup F1 | ε RDP / PRV |",
             "|---|---|---|---|---|---|---|---|"]
    for s in SETTINGS:
        for t in TARGETS:
            sa, pa = values(s, f"scratch_eps{t}", "auc"), values(s, f"pub_sup_eps{t}", "auc")
            sf, pf = values(s, f"scratch_eps{t}", "f1"), values(s, f"pub_sup_eps{t}", "f1")
            na = values(s, "fedavg", "auc")
            e = values(s, f"pub_sup_eps{t}", "epsilon_worst").mean()
            q = values(s, f"pub_sup_eps{t}", "epsilon_worst_prv").mean()
            lines.append(f"| {s} | {t} | {sa.mean():.4f} | {pa.mean():.4f} | {na.mean():.4f} | "
                         f"{sf.mean():.4f} | {pf.mean():.4f} | {e:.2f} / {q:.2f} |")

    family = [(s, t, paired(s, f"pub_sup_eps{t}", f"scratch_eps{t}", "auc")) for s in SETTINGS for t in TARGETS]
    adj = holm(np.array([r["p"] for _, _, r in family]))
    lines += ["\n## Primary family: pub_sup − scratch, ΔAUC (Holm over 14)\n",
              "| Setting | ε | ΔAUC [95% CI] | p | p (Holm) | Result |", "|---|---|---|---|---|---|"]
    sig = {}
    for (s, t, r), pa in zip(family, adj):
        res = "gain" if r["diff"] > 0 and pa < 0.05 else "loss" if pa < 0.05 else "n.s."
        sig[(s, t)] = res
        lines.append(f"| {s} | {t} | {r['diff']:+.4f} [±{r['ci95']:.4f}] | {r['p']:.4g} | {pa:.4g} | {res} |")

    lines += ["\n## Descriptive: pub_sup (DP) − non-private fedavg, ΔAUC\n",
              "| Setting | ε | ΔAUC [95% CI] | p |", "|---|---|---|---|"]
    for s in SETTINGS:
        for t in TARGETS:
            r = paired(s, f"pub_sup_eps{t}", "fedavg", "auc")
            lines.append(f"| {s} | {t} | {r['diff']:+.4f} [±{r['ci95']:.4f}] | {r['p']:.4g} |")

    main_wins = sum(sig[(f"{ds}_rand0.05", 3)] == "gain" for ds in ("edgeiiot", "toniot", "botiot"))
    main_ok = main_wins >= 2
    real_ok = main_ok and sig[("toniot_srcip0.2", 3)] == "gain"
    lines += [f"\nMain claim (random 5%, ε = 3, ≥ 2 of 3 datasets): {main_wins}/3 → "
              f"**{'CONFIRMED' if main_ok else 'NOT CONFIRMED'}**",
              f"\nRealistic claim (also TON-IoT source-IP, ε = 3): "
              f"**{'CONFIRMED' if real_ok else 'NOT CONFIRMED'}**\n"]
    text = "\n".join(lines)
    open(f"reports/{REPORT}.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
