"""E5/E6 and original-vs-corrected comparison for the public-pretraining experiments.

    python analyze_corrected.py
Writes reports/original_vs_corrected.md, reports/incremental_private_value.md,
reports/realistic_ids_evaluation.md and reports/corrected_summary.json (used by paper tables).
"""

import json

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from evaluate_followup import holm

NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "botiot": "Bot-IoT"}
CONFIRM_SETTINGS = [f"{ds}_rand{f}" for f in ("0.05", "0.2") for ds in NAMES] + ["toniot_srcip0.2"]
SRCIP = list(NAMES)


def load(root, setting, name, seeds, key="auc"):
    return np.array([json.load(open(f"{root}/{setting}/{name}/seed_{s}.json"))[key] for s in seeds])


def ci(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.std(ddof=1)), float(h)


def label(setting):
    if setting in NAMES:
        return f"{NAMES[setting]}, other machines (300–309)"
    ds, rest = setting.split("_")
    pool = "other machines" if rest.startswith("srcip") else f"random {float(rest[4:]) * 100:g}%"
    return f"{NAMES[ds]}, {pool}"


def groups():
    """(family, setting label, root_v1, root_v2, setting dir, seeds) for every public setting."""
    out = [("confirm", s, "outputs_public_confirm", "outputs_public_confirm_v2", s, range(200, 210))
           for s in CONFIRM_SETTINGS]
    out += [("srcip", s, "outputs_public_srcip", "outputs_public_srcip_v2", s, range(300, 310)) for s in SRCIP]
    return out


def original_vs_corrected(summary):
    lines = ["# Public pretraining: original vs corrected preprocessing\n",
             "Original: column selection and median imputation fitted on the full training split (private rows "
             "included). Corrected: all preprocessing fitted on the public pool only. Same seeds, public pools "
             "and client partitions. AUC, mean over 10 seeds.\n",
             "| Setting | ε | Features (orig → corr.) | Scratch | Public + DP | Public only | Non-private |", "|---|---|---|---|---|---|---|"]
    for fam, s, r1, r2, sd, seeds in groups():
        f1 = json.load(open(f"{r1}/{sd}/scratch_eps3/seed_{seeds[0]}.json"))["clients"]
        nf2 = json.load(open(f"{r2}/{sd}/scratch_eps3/seed_{seeds[0]}.json")).get("n_features")
        nf1 = int(np.load(f"data_clean/{sd.split('_')[0]}/X_train.npy", mmap_mode="r").shape[1])  # legacy features
        for t in (3, 8):
            cells = []
            for name in (f"scratch_eps{t}", f"pub_sup_eps{t}", "public_only", "fedavg"):
                try:
                    v1 = load(r1, sd, name, seeds).mean()
                except FileNotFoundError:
                    v1 = summary.get("public_only_v1", {}).get(sd, float("nan"))
                v2 = load(r2, sd, name, seeds).mean()
                cells.append(f"{v1:.4f} → {v2:.4f}")
            lines.append(f"| {label(s)} | {t} | {nf1} → {nf2} | " + " | ".join(cells) + " |")
        del f1
    open("reports/original_vs_corrected.md", "w").write("\n".join(lines) + "\n")


def incremental(summary):
    """Δ_init = pub_sup − scratch (both DP); Δ_private = pub_sup − public_only. Corrected runs."""
    rows = []
    for fam, s, _, r2, sd, seeds in groups():
        po = load(r2, sd, "public_only", seeds)
        for t in (3, 8):
            ps, sc = load(r2, sd, f"pub_sup_eps{t}", seeds), load(r2, sd, f"scratch_eps{t}", seeds)
            rows.append({"family": fam, "setting": sd, "label": label(s), "eps": t,
                         "init": ci(ps - sc), "p_init": float(stats.ttest_rel(ps, sc).pvalue),
                         "private": ci(ps - po), "p_private": float(stats.ttest_rel(ps, po).pvalue)})
    # Holm only inside the pre-declared families, re-applied to the corrected runs:
    #   confirm family = 14 Δ_init tests; srcip family = 6 Δ_init + 6 Δ_private tests.
    conf = [r for r in rows if r["family"] == "confirm"]
    for r, a in zip(conf, holm(np.array([r["p_init"] for r in conf]))):
        r["p_init_holm"] = float(a)
    src = [r for r in rows if r["family"] == "srcip"]
    adj = holm(np.array([p for r in src for p in (r["p_private"], r["p_init"])]))
    for i, r in enumerate(src):
        r["p_private_holm"], r["p_init_holm"] = float(adj[2 * i]), float(adj[2 * i + 1])
    summary["incremental"] = rows
    fmt = lambda c: f"{c[0]:+.4f} ± {c[1]:.4f} [±{c[2]:.4f}]"
    pf = lambda r, k: (f"{r[k]:.3g}" if k in r else "descriptive")
    lines = ["# Incremental value of private federated training (corrected runs)\n",
             "Δ_init = AUC(public + DP) − AUC(DP from scratch); Δ_private = AUC(public + DP) − AUC(public only). "
             "Mean ± sd [95% CI half-width] over 10 seeds. Holm p-values only where the comparison belongs to a "
             "pre-declared family (14-test confirmatory family for Δ_init; 12-test source-IP family for both "
             "Δ in the source-IP rows). Δ_private on random pools was not in any pre-declared family and is "
             "descriptive.\n",
             "| Setting | ε | Δ_init | Holm p | Δ_private | Holm p |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['eps']} | {fmt(r['init'])} | {pf(r, 'p_init_holm')} | "
                     f"{fmt(r['private'])} | {pf(r, 'p_private_holm')} |")
    wins = [ds for ds in SRCIP if all(next(r for r in src if r["setting"] == ds and r["eps"] == 3)[k + "_holm"] < 0.05
                                      and next(r for r in src if r["setting"] == ds and r["eps"] == 3)[k.replace("p_", "")][0] > 0
                                      for k in ("p_init", "p_private"))]
    summary["srcip_rule_wins_v2"] = wins
    lines.append(f"\nSource-IP pre-declared rule re-applied to the corrected runs: datasets where public + DP beats "
                 f"both baselines at ε = 3: {wins or 'none'} → **{'CONFIRMED' if len(wins) >= 2 else 'NOT CONFIRMED'}**.\n")
    open("reports/incremental_private_value.md", "w").write("\n".join(lines) + "\n")


def prevalence_metrics(scores, y, prevalence, rng, reps=50):
    """Subsample attacks so that they make up `prevalence` of the test set; threshold fixed at 0.5."""
    ben, att = np.where(y == 0)[0], np.where(y == 1)[0]
    n_att = int(round(prevalence / (1 - prevalence) * len(ben)))
    out = []
    for _ in range(reps):
        idx = np.concatenate([ben, rng.choice(att, n_att, replace=False)])
        yy, ss = y[idx], scores[idx]
        pred = ss >= 0.5
        out.append([precision_score(yy, pred, zero_division=0), recall_score(yy, pred),
                    f1_score(yy, pred, zero_division=0), average_precision_score(yy, ss)])
    return np.mean(out, axis=0)


def realistic(summary):
    rng = np.random.default_rng(0)
    lines = ["# Operational metrics (corrected runs, ε = 3, mean over 10 seeds)\n",
             "Threshold fixed at 0.5 (argmax), chosen without test data. TPR@1%FPR: highest true-positive rate with "
             "false-positive rate ≤ 1% (threshold-free). Prevalence rows subsample attacks in the test set to the "
             "stated share (50 repetitions per seed); recall is unchanged by construction.\n",
             "| Setting | Method | ROC-AUC | PR-AUC | TPR@1%FPR | FPR | Recall | Precision (50%) | Precision (10%) | Precision (1%) | F1 (1%) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for fam, s, _, r2, sd, seeds in groups():
        ds = sd.split("_")[0]
        y = np.load(f"data_clean/{ds}/y_test.npy")
        for name, lab in (("scratch_eps3", "DP scratch"), ("pub_sup_eps3", "Public + DP"), ("public_only", "Public only"),
                          ("fedavg", "Non-private")):
            res = [json.load(open(f"{r2}/{sd}/{name}/seed_{k}.json")) for k in seeds]
            sc = [np.load(f"{r2}/{sd}/{name}/seed_{k}_scores.npy").astype(np.float32) for k in seeds]
            p10 = np.mean([prevalence_metrics(x, y, 0.10, rng) for x in sc], axis=0)
            p01 = np.mean([prevalence_metrics(x, y, 0.01, rng) for x in sc], axis=0)
            m = lambda k: np.mean([r[k] for r in res])
            row = dict(setting=sd, label=label(s), method=lab, auc=m("auc"), pr_auc=m("pr_auc"), tpr1=m("tpr_at_fpr1"),
                       fpr=m("fpr"), recall=m("recall"), precision=m("precision"), prec10=p10[0], prec01=p01[0], f1_01=p01[2])
            table.append(row)
            lines.append(f"| {row['label']} | {lab} | {row['auc']:.4f} | {row['pr_auc']:.4f} | {row['tpr1']:.3f} | "
                         f"{row['fpr']:.4f} | {row['recall']:.3f} | {row['precision']:.3f} | {row['prec10']:.3f} | "
                         f"{row['prec01']:.3f} | {row['f1_01']:.3f} |")
    summary["realistic"] = table
    open("reports/realistic_ids_evaluation.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    summary = {"public_only_v1": {k: v["auc"] for k, v in json.load(open("reports/public_only_baseline.json")).items()}}
    original_vs_corrected(summary)
    incremental(summary)
    realistic(summary)
    json.dump(summary, open("reports/corrected_summary.json", "w"), indent=1)
    print(open("reports/original_vs_corrected.md").read())
    print(open("reports/incremental_private_value.md").read())
