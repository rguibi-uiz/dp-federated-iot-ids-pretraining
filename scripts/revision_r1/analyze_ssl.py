"""Revision R1, Parts A, B2 and E for self-supervised pretraining (reports/PREDECLARED_revision_r1.md).

    python scripts/revision_r1/analyze_ssl.py [--only-b2]
Writes reports/revision_r1/ssl_decision.json and .md
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "revision_r1"))
os.chdir(ROOT)
import stats as S  # noqa: E402

DATASETS = ("edgeiiot", "toniot", "botiot")
R = "results/revision_r1"
VARIANTS = [("fed_cssl_dp", "Contrastive, every round"), ("fed_cssl_dp_w5", "Contrastive, warm-up 5"),
            ("fed_mfr_dp", "Masked reconstr., every round"), ("fed_mfr_dp_w5", "Masked reconstr., warm-up 5"),
            ("fed_scarf_dp", "SCARF, every round"), ("fed_scarf_dp_w5", "SCARF, warm-up 5")]


def load(root, ds, lf, tag, seeds):
    js = [json.load(open(f"{root}/{ds}/lf{lf:g}/{tag}/seed_{s}.json")) for s in seeds]
    nz = [np.load(f"{root}/{ds}/lf{lf:g}/{tag}/seed_{s}.npz") for s in seeds]
    return js, [z["scores"].astype(np.float64) for z in nz], [z["pred"].astype(int) for z in nz]


def warmup_test(root, suffix, label):
    """Table 7 rule on full test (F1 at the default decision, AUC safety) + F1 at Rule F on T, + bootstraps."""
    seeds = range(100, 130)
    rows = []
    for ds in DATASETS:
        y = np.load(f"data_clean/{ds}/y_test.npy")
        V, T = S.halves(ds)
        ja, sa, pa = load(root, ds, 0.05, f"fed_cssl_dp_w5_{suffix}", seeds)
        jb, sb, pb = load(root, ds, 0.05, f"fedavg_dp_{suffix}", seeds)
        r = {"dataset": ds, "setting": label}
        r["f1"] = S.paired([j["f1"] for j in ja], [j["f1"] for j in jb])
        r["auc"] = S.paired([j["auc"] for j in ja], [j["auc"] for j in jb])
        cal = lambda s: (s >= S.threshold_f1(s[V], y[V])).astype(int)
        fT = lambda pred: S.rates(y[T], pred[T])["f1"]
        r["f1_T_fixed"] = S.paired([fT(p) for p in pa], [fT(p) for p in pb])
        r["f1_T_ruleF"] = S.paired([fT(cal(s)) for s in sa], [fT(cal(s)) for s in sb])
        r["boot_auc"] = S.hierarchical_bootstrap(sa, sb, y, "auc")
        r["boot_f1"] = S.hierarchical_bootstrap(pa, pb, y, "f1")
        r["boot_f1_T_ruleF"] = S.hierarchical_bootstrap([cal(s)[T] for s in sa], [cal(s)[T] for s in sb], y[T], "f1")
        r["eps"] = float(np.mean([j["epsilon_worst"] for j in jb]))
        r["sigma"] = float(np.mean([j["sigma"] for j in jb]))
        rows.append(r)
    for key in ("f1", "auc", "f1_T_fixed", "f1_T_ruleF"):
        for r, p in zip(rows, S.holm([r[key]["p"] for r in rows])):
            r[key]["p_holm"] = float(p)
    return rows


def main_family(eps):
    seeds = range(10)
    fam = []
    for ds in DATASETS:
        y = np.load(f"data_clean/{ds}/y_test.npy")
        jr, sr, _ = load(f"{R}/ssl", ds, 0.2, f"fedavg_dp_eps{eps}", seeds)
        for tag, name in VARIANTS:
            jv, sv, _ = load(f"{R}/ssl", ds, 0.2, f"{tag}_eps{eps}", seeds)
            r = {"dataset": ds, "variant": name, "tag": tag, "eps": eps,
                 "auc_ref": [j["auc"] for j in jr], "auc_var": [j["auc"] for j in jv]}
            r["test"] = S.paired(r["auc_var"], r["auc_ref"])
            r["boot"] = S.hierarchical_bootstrap(sv, sr, y, "auc")
            r["eps_worst"] = float(np.mean([j["epsilon_worst"] for j in jv]))
            fam.append(r)
    for r, p in zip(fam, S.holm([r["test"]["p"] for r in fam])):
        r["test"]["p_holm"] = float(p)
    wins = {}
    for r in fam:
        if r["test"]["diff"] > 0 and r["test"]["p_holm"] < 0.05:
            wins.setdefault(r["variant"], []).append(r["dataset"])
    verdict = "SUPPORTED" if any(len(v) >= 2 for v in wins.values()) else "NOT SUPPORTED"
    return fam, wins, verdict


def table7_verdict(rows):
    wins = [r["dataset"] for r in rows if r["f1"]["diff"] > 0 and r["f1"]["p_holm"] < 0.05]
    losses = {r["dataset"] for r in rows if r["auc"]["diff"] < 0 and r["auc"]["p_holm"] < 0.05}
    clean = [d for d in wins if d not in losses]
    return ("CONFIRMED" if len(clean) >= 2 else "NOT CONFIRMED"), wins, sorted(losses)


def fmt(t, key="diff"):
    return f"{t[key]:+.4f} [±{t['ci95']:.4f}], p={t['p']:.3g}, Holm={t.get('p_holm', float('nan')):.3g}, W={t['p_wilcoxon']:.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-b2", action="store_true")
    a = ap.parse_args()
    out, lines = {}, ["# Revision R1 — self-supervised pretraining (Parts A, B2, E)\n"]
    blocks = [("sigma1", f"{R}/reexec_table7", "s1")] + ([] if a.only_b2 else [("eps8", f"{R}/ssl", "eps8"), ("eps3", f"{R}/ssl", "eps3")])
    for label, root, suffix in blocks:
        rows = warmup_test(root, suffix, label)
        v, wins, losses = table7_verdict(rows)
        out[f"warmup_{label}"] = {"rows": rows, "verdict": v, "f1_wins": wins, "auc_losses": losses}
        lines += [f"\n## Warm-up 5 vs FedAvg+DP, 5% labels, seeds 100–129 — {label}\n",
                  f"Table 7 rule (F1 at default decision, AUC safety): **{v}** (F1 wins {wins}, AUC losses {losses})\n",
                  "| Dataset | ε | ΔF1 (full test, 0.5) | ΔAUC | ΔF1 on T, 0.5 | ΔF1 on T, Rule F | boot ΔAUC | boot ΔF1 | boot ΔF1 T Rule F |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            b = lambda k: f"{r[k]['point']:+.4f} [{r[k]['lo']:+.4f}, {r[k]['hi']:+.4f}]"
            lines.append(f"| {r['dataset']} | {r['eps']:.1f} | {fmt(r['f1'])} | {fmt(r['auc'])} | {fmt(r['f1_T_fixed'])} | "
                         f"{fmt(r['f1_T_ruleF'])} | {b('boot_auc')} | {b('boot_f1')} | {b('boot_f1_T_ruleF')} |")
    if not a.only_b2:
        for eps in (8, 3):
            fam, wins, verdict = main_family(eps)
            out[f"main_eps{eps}"] = {"family": fam, "wins": wins, "verdict": verdict}
            lines += [f"\n## Main comparison at ε = {eps} (label fraction 0.2, seeds 0–9; Holm over 18)\n",
                      f"'Self-supervised pretraining helps at ε = {eps}': **{verdict}** (significant gains: {wins or 'none'})\n",
                      "| Dataset | Variant | FedAvg+DP AUC | Variant AUC | ΔAUC [95% CI], p, Holm, Wilcoxon | bootstrap ΔAUC |",
                      "|---|---|---|---|---|---|"]
            for r in fam:
                t, b = r["test"], r["boot"]
                lines.append(f"| {r['dataset']} | {r['variant']} | {t['b']:.4f} | {t['a']:.4f} | {fmt(t)} | "
                             f"{b['point']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] |")
    os.makedirs("reports/revision_r1", exist_ok=True)
    name = "ssl_decision_b2" if a.only_b2 else "ssl_decision"
    json.dump(out, open(f"reports/revision_r1/{name}.json", "w"), indent=1)
    open(f"reports/revision_r1/{name}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
