"""Pre-declared analysis of the machine-disjoint runs (PREDECLARED_MACHINE_DISJOINT.md, section 8).

Unit of inference: the outer split (one held-out major attacker plus held-out benign hosts). Training seeds
within a split are averaged first; they are not independent samples of unseen machines.

    python experiments/machine_disjoint/analyze.py
Writes results/machine_disjoint/{summary.json, runs.csv, per_group.csv} and reports/machine_disjoint/results_tables.md
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split import MANIFEST, load_pooled, partition_indices  # noqa: E402

RUNS = "results/machine_disjoint/runs"
OUT = "results/machine_disjoint"
METHODS = ["public_only", "scratch_eps3", "pub_sup_eps3", "scratch_eps8", "pub_sup_eps8", "fedavg"]
METRICS = ["auc", "pr_auc", "f1", "precision", "recall", "fpr", "tpr_at_fpr1"]
THRESH = 0.01       # practical threshold on the mean split-level AUC difference
PRIMARY = ("toniot", 3)


def load():
    runs = {}
    for f in glob.glob(f"{RUNS}/*/split*/*/seed_*.json"):
        r = json.load(open(f))
        name = os.path.basename(os.path.dirname(f))
        runs[(r["dataset"], r["split"], name, r["seed"])] = r
    return runs


def decide(split_means):
    d = np.asarray(split_means)
    if (d > 0).all() and d.mean() >= THRESH:
        return "POSITIVE"
    if (d < 0).all() and d.mean() <= -THRESH:
        return "NEGATIVE"
    return "NOT ESTABLISHED"


def outcome(d_init, d_priv):
    """Outcome label A-E of the mission brief from the two primary decisions."""
    if d_init == "POSITIVE" and d_priv == "POSITIVE":
        return "A: Public + DP better than both baselines"
    if d_init == "POSITIVE":
        return "B: better than DP from scratch; added value over public-only not established"
    if d_priv == "POSITIVE":
        return "C: better than public-only; benefit over DP from scratch not established"
    if d_init == "NEGATIVE" and d_priv == "NEGATIVE":
        return "D: worse than both baselines"
    return "no consistent difference in either primary comparison"


def comparisons(runs, ds, splits, seeds):
    out = {}
    for eps in (3, 8):
        pairs = {"delta_init": (f"pub_sup_eps{eps}", f"scratch_eps{eps}"),
                 "delta_private": (f"pub_sup_eps{eps}", "public_only"),
                 "nonprivate_minus_scratch": ("fedavg", f"scratch_eps{eps}")}
        for name, (a, b) in pairs.items():
            per_split, per_seed = [], []
            for k in splits:
                d = [runs[(ds, k, a, s)]["auc"] - runs[(ds, k, b, s)]["auc"] for s in seeds]
                per_seed.append(d)
                per_split.append(float(np.mean(d)))
            m = float(np.mean(per_split))
            K = len(per_split)
            half = float(stats.t.ppf(0.975, K - 1) * np.std(per_split, ddof=1) / np.sqrt(K)) if K > 1 else None
            out[f"eps{eps}/{name}"] = {
                "a": a, "b": b, "split_means": per_split, "mean_over_splits": m,
                "t95_over_splits": [m - half, m + half] if half is not None else None,
                "min_split": min(per_split), "max_split": max(per_split),
                "seed_level_range": [float(np.min(per_seed)), float(np.max(per_seed))],
                "decision": decide(per_split)}
    return out


def per_group(runs, ds, splits, seeds):
    """Per held-out group: recall for attack rows, FPR for benign rows, AUC where a group has both classes."""
    man = json.load(open(MANIFEST))["datasets"][ds]
    _, y, g, _ = load_pooled(ds)
    rows = []
    for k in splits:
        idx = partition_indices(g, man["splits"][k])["test"]
        gt, yt = g[idx], y[idx]
        for m in METHODS:
            for s in seeds:
                z = np.load(f"{RUNS}/{ds}/split{k}/{m}/seed_{s}.npz")
                for ip in np.unique(gt):
                    sel = gt == ip
                    yy, pp, sc = yt[sel], z["pred"][sel], z["scores"][sel]
                    rows.append({"dataset": ds, "split": k, "method": m, "seed": s, "group": ip,
                                 "benign": int((yy == 0).sum()), "attack": int((yy == 1).sum()),
                                 "fpr": float(pp[yy == 0].mean()) if (yy == 0).any() else "",
                                 "recall": float(pp[yy == 1].mean()) if (yy == 1).any() else "",
                                 "auc": float(roc_auc_score(yy, sc)) if len(np.unique(yy)) == 2 else ""})
    return rows


def main():
    runs = load()
    man = json.load(open(MANIFEST))["datasets"]
    summary, all_rows, groups = {}, [], []
    seeds = sorted({key[3] for key in runs})
    expected = sum(len(d["splits"]) for d in man.values()) * len(seeds) * len(METHODS)
    for ds, d in man.items():
        splits = [s["k"] for s in d["splits"]]
        missing = [(ds, k, m, s) for k in splits for m in METHODS for s in seeds if (ds, k, m, s) not in runs]
        if missing:
            raise SystemExit(f"missing runs, analysis not performed: {missing[:5]} ... ({len(missing)})")
        table = {}
        for k in splits:
            for m in METHODS:
                vals = {x: [runs[(ds, k, m, s)][x] for s in seeds] for x in METRICS}
                table[f"split{k}/{m}"] = {x: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                                          for x, v in vals.items()}
                for s in seeds:
                    r = runs[(ds, k, m, s)]
                    all_rows.append({"dataset": ds, "split": k, "test_major": d["splits"][k]["test_major"],
                                     "method": m, "seed": s, **{x: r[x] for x in METRICS},
                                     **{x: r[x] for x in ("tn", "fp", "fn", "tp")},
                                     "sigma": r.get("sigma"), "eps_rdp": r.get("epsilon_worst"),
                                     "eps_prv": r.get("epsilon_worst_prv")})
        for m in METHODS:   # mean over splits of split means
            table[f"all/{m}"] = {x: {"mean": float(np.mean([table[f'split{k}/{m}'][x]['mean'] for k in splits]))}
                                 for x in METRICS}
        comp = comparisons(runs, ds, splits, seeds)
        summary[ds] = {"splits": len(splits), "seeds": seeds, "metrics": table, "comparisons": comp,
                       "outcome_eps3": outcome(comp["eps3/delta_init"]["decision"], comp["eps3/delta_private"]["decision"]),
                       "outcome_eps8": outcome(comp["eps8/delta_init"]["decision"], comp["eps8/delta_private"]["decision"])}
        groups += per_group(runs, ds, splits, seeds)
    summary["primary"] = {"dataset": PRIMARY[0], "eps": PRIMARY[1], "outcome": summary[PRIMARY[0]]["outcome_eps3"]}
    summary["n_runs"] = len(runs)
    summary["n_expected"] = expected
    os.makedirs(OUT, exist_ok=True)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    for name, rows in (("runs.csv", all_rows), ("per_group.csv", groups)):
        with open(f"{OUT}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write_tables(summary, man)
    print(json.dumps({ds: {"outcome_eps3": summary[ds]["outcome_eps3"], "outcome_eps8": summary[ds]["outcome_eps8"]}
                      for ds in man}, indent=1))


def write_tables(summary, man):
    L = ["# Machine-disjoint evaluation: result tables (generated by analyze.py)", ""]
    for ds, d in man.items():
        s = summary[ds]
        L += [f"## {ds}", "", "Mean over seeds (sd) per outer split; `all` = mean of split means.", "",
              "| Split (test attacker) | Test benign/attack | Method | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | TPR@1%FPR |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for sp in d["splits"]:
            c = sp["counts"]["test"]
            for m in METHODS:
                t = s["metrics"][f"split{sp['k']}/{m}"]
                L.append(f"| {sp['k']} ({sp['test_major']}) | {c['benign']}/{c['attack']} | {m} | "
                         + " | ".join(f"{t[x]['mean']:.3f} ({t[x]['sd']:.3f})" for x in METRICS) + " |")
        for m in METHODS:
            t = s["metrics"][f"all/{m}"]
            L.append(f"| all | | {m} | " + " | ".join(f"{t[x]['mean']:.3f}" for x in METRICS) + " |")
        L += ["", "| Comparison | Split means | Mean | t95 over splits (descriptive) | Seed-level range | Decision |",
              "|---|---|---|---|---|---|"]
        for name, c in s["comparisons"].items():
            ci = "—" if c["t95_over_splits"] is None else f"[{c['t95_over_splits'][0]:+.3f}, {c['t95_over_splits'][1]:+.3f}]"
            L.append(f"| {name} | {', '.join(f'{v:+.3f}' for v in c['split_means'])} | {c['mean_over_splits']:+.3f} | {ci} | "
                     f"[{c['seed_level_range'][0]:+.3f}, {c['seed_level_range'][1]:+.3f}] | {c['decision']} |")
        L += ["", f"Outcome at ε=3: **{s['outcome_eps3']}**; at ε=8: **{s['outcome_eps8']}**", ""]
    L.append(f"Primary (pre-declared): {summary['primary']}")
    os.makedirs("reports/machine_disjoint", exist_ok=True)
    open("reports/machine_disjoint/results_tables.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
