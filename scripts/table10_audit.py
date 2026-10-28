"""Table 10 audit from the re-executed runs (exact argmax decisions, float32 scores).

Writes reports/final_audit/table10_raw_confusion_matrices.csv, table10_metric_reconciliation.csv and
table10_metrics.json (source for the corrected manuscript Table 10).

Definitions (fixed before recomputation, matching the manuscript text):
- decisions: argmax of the two logits (a 0.5 tie counts as benign), threshold not tuned on test data;
- TPR@1%FPR: largest TPR among empirical ROC points with FPR <= 0.01 (sklearn roc_curve, no interpolation),
  checked to be achievable by thresholding the scores;
- 1% prevalence: keep all benign test records, draw round(0.01/0.99 * n_benign) attack records without
  replacement, 50 repetitions per run (generator seeded by the run seed); precision and F1 at the fixed decisions.
  The per-run value is the mean over repetitions; the table reports the mean over the 10 runs, and the
  reconciliation also reports precision from pooled confusion matrices and from mean rates.
"""
import csv
import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, ".")
from scripts.regenerate_table10 import METHODS, OUT, SETTINGS  # noqa: E402

PI, REPS = 0.01, 50
LABEL = {"scratch_eps3": "DP scratch", "pub_sup_eps3": "Public + DP", "public_only": "Public only", "fedavg": "Non-private"}


def conf(y, pred):
    return dict(tn=int(((pred == 0) & (y == 0)).sum()), fp=int(((pred == 1) & (y == 0)).sum()),
                fn=int(((pred == 0) & (y == 1)).sum()), tp=int(((pred == 1) & (y == 1)).sum()))


def rates(c):
    tpr = c["tp"] / (c["tp"] + c["fn"])
    fpr = c["fp"] / (c["fp"] + c["tn"])
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    f1 = 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"])
    return tpr, fpr, prec, f1


def prevalence(y, pred, rng):
    ben, att = np.where(y == 0)[0], np.where(y == 1)[0]
    n_att = int(round(PI / (1 - PI) * len(ben)))
    out = []
    for _ in range(REPS):
        idx = np.concatenate([ben, rng.choice(att, n_att, replace=False)])
        c = conf(y[idx], pred[idx])
        _, _, p, f = rates(c)
        out.append((p, f, c["tp"], c["fp"]))
    return np.array(out), n_att / (n_att + len(ben))


def analytic_precision(tpr, fpr):
    return PI * tpr / (PI * tpr + (1 - PI) * fpr) if tpr + fpr > 0 else 0.0


def main():
    old = {(r["setting"], r["method"]): r for r in json.load(open("reports/corrected_summary.json"))["realistic"]}
    raw, recon, table = [], [], []
    for root, setting, _, _, seeds in SETTINGS:
        ds = setting.split("_")[0]
        y = np.load(f"data_clean/{ds}/y_test.npy")
        for m in METHODS:
            per = []
            for k in seeds:
                d = f"{OUT}/{root}/{setting}/{m}/seed_{k}"
                pred, sc = np.load(d + "_pred.npy"), np.load(d + "_scores32.npy")
                c = conf(y, pred)
                tpr, fpr, prec, f1 = rates(c)
                f_c, t_c, thr = roc_curve(y, sc)
                ok = f_c <= 0.01
                tpr1 = float(t_c[ok].max())
                t_star = thr[ok][np.argmax(t_c[ok])]
                achieved_tpr = float((sc[y == 1] >= t_star).mean())
                achieved_fpr = float((sc[y == 0] >= t_star).mean())
                pv, prev = prevalence(y, pred, np.random.default_rng(k))
                row = dict(setting=setting, method=m, seed=k, **c, tpr=tpr, fpr=fpr, precision=prec, f1=f1,
                           auc=float(roc_auc_score(y, sc)), pr_auc=float(average_precision_score(y, sc)),
                           tpr_at_fpr1=tpr1, tpr1_threshold=float(t_star), tpr1_achieved=achieved_tpr,
                           fpr_at_tpr1_threshold=achieved_fpr, prevalence=prev,
                           prec_at_1pct=float(pv[:, 0].mean()), f1_at_1pct=float(pv[:, 1].mean()),
                           prec_at_1pct_analytic=analytic_precision(tpr, fpr), degenerate=fpr >= 0.99)
                raw.append(row)
                per.append(row)
            mean = lambda key: float(np.mean([r[key] for r in per]))
            pooled = {k2: sum(r[k2] for r in per) for k2 in ("tn", "fp", "fn", "tp")}
            ptpr, pfpr, _, _ = rates(pooled)
            o = old[(setting, LABEL[m])]
            entry = dict(setting=setting, method=LABEL[m], auc=mean("auc"), pr_auc=mean("pr_auc"),
                         tpr1=mean("tpr_at_fpr1"), fpr=mean("fpr"), recall=mean("tpr"),
                         prec01=mean("prec_at_1pct"), f1_01=mean("f1_at_1pct"),
                         prec01_pooled=analytic_precision(ptpr, pfpr), degenerate=int(sum(r["degenerate"] for r in per)),
                         prevalence=mean("prevalence"))
            table.append(entry)
            recon.append(dict(setting=setting, method=LABEL[m], mean_tpr=entry["recall"], mean_fpr=entry["fpr"],
                              A_precision_from_mean_rates=analytic_precision(entry["recall"], entry["fpr"]),
                              B_mean_per_seed_analytic=mean("prec_at_1pct_analytic"),
                              C_mean_monte_carlo=entry["prec01"], D_pooled_confusion=entry["prec01_pooled"],
                              E_reported_oct28=o["prec01"], new_minus_reported=entry["prec01"] - o["prec01"],
                              f1_01_new=entry["f1_01"], f1_01_reported=o["f1_01"],
                              fpr_new=entry["fpr"], fpr_reported=o["fpr"], recall_new=entry["recall"],
                              recall_reported=o["recall"], degenerate_seeds=entry["degenerate"],
                              min_seed_fpr=min(r["fpr"] for r in per), max_seed_fpr=max(r["fpr"] for r in per)))
    for name, rows in (("table10_raw_confusion_matrices", raw), ("table10_metric_reconciliation", recon)):
        with open(f"reports/final_audit/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    json.dump(table, open("reports/final_audit/table10_metrics.json", "w"), indent=1)
    gap = max(abs(r["tpr1_achieved"] - r["tpr_at_fpr1"]) for r in raw)
    over = max(r["fpr_at_tpr1_threshold"] for r in raw)
    print(f"{len(raw)} runs; TPR@1%FPR achievable: max |achieved - reported| = {gap:.2e}, max FPR at that threshold = {over:.4f}")
    print(f"prevalence used: {min(r['prevalence'] for r in raw):.4%} .. {max(r['prevalence'] for r in raw):.4%}")
    for r in recon:
        print(f"{r['setting']:18s} {r['method']:12s} A {r['A_precision_from_mean_rates']:.3f} B {r['B_mean_per_seed_analytic']:.3f} "
              f"C {r['C_mean_monte_carlo']:.3f} D {r['D_pooled_confusion']:.3f} E(old) {r['E_reported_oct28']:.3f} "
              f"Δ {r['new_minus_reported']:+.4f} degenerate {r['degenerate_seeds']}")


if __name__ == "__main__":
    main()
