"""Paper tables (LaTeX), computed from reports/ and the run outputs. Run from the repo root:

    python paper/make_tables.py
"""

import json
import os

import numpy as np
from scipy import stats

from evaluate_followup import holm

OUT = "paper/tables"
DATASETS = ["edgeiiot", "toniot", "botiot"]
NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "botiot": "Bot-IoT"}


def vals(paths, metric):
    return np.array([json.load(open(p))[metric] for p in paths])


def seeds(root, tag, rng):
    return [f"{root}/{tag}/seed_{s}.json" for s in rng]


def ms(v, d=4):
    return f"{v.mean():.{d}f} $\\pm$ {v.std(ddof=1):.{d}f}"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/{name}.tex", "w").write(body)


def leakage():
    rows = []
    for ds in DATASETS:
        r = json.load(open(f"reports/data_cleaning_{ds}.json"))
        d, lg = r["dedup"], r["legacy"]
        rows.append(f"{NAMES[ds]} & {d['rows_before_dedup']:,} & {d['exact_duplicates_removed']:,} & "
                    f"{d['conflicting_label_rows_removed']:,} & {2 * r['balance']['per_class']:,} & "
                    f"{r['num_features']} & {100 * lg['test_overlap_frac']:.1f}\\% & 0\\% \\\\")
    write("tab_leakage", "\n".join(rows) + "\n")


def split_diag():
    r = json.load(open("reports/split_diagnostic_toniot.json"))
    label = {"legacy": "Original split (duplicates across train/test)", "dedup": "Deduplicated, random split",
             "srcip": "Deduplicated, split by source IP"}
    rows = [f"{label[k]} & {r[k]['logreg']['f1']:.3f} & {r[k]['logreg']['auc']:.3f} & "
            f"{r[k]['hgb']['f1']:.3f} & {r[k]['hgb']['auc']:.4f} \\\\" for k in ("legacy", "dedup", "srcip")]
    write("tab_split_diag", "\n".join(rows) + "\n")


def main_grid():
    methods = [("centralized", "Centralized (all labels)"), ("fedavg", "FedAvg"), ("fed_cssl", "Fed-CSSL"),
               ("fedprox_mu0.01", "FedProx ($\\mu=0.01$)"), ("fedavg_dp_s1", "FedAvg+DP"),
               ("fedprox_dp_mu0.01_s1", "FedProx+DP ($\\mu=0.01$)"), ("fedprox_dp_mu1_s1", "FedProx+DP ($\\mu=1$)"),
               ("fed_cssl_dp_s1", "Fed-CSSL-DP (every round)"), ("fed_cssl_dp_w5_s1", "Fed-CSSL-DP (warm-up 5)")]
    rows = []
    for tag, label in methods:
        cells = [ms(vals(seeds(f"outputs/{ds}/lf0.2", tag, range(10)), "auc")) for ds in DATASETS]
        if tag == "fedprox_dp_mu1_s1":
            rows.append("\\midrule")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    eps = [vals(seeds(f"outputs/{ds}/lf0.2", "fedavg_dp_s1", range(10)), "epsilon_worst").mean() for ds in DATASETS]
    write("tab_main_grid", "\n".join(rows) + "\n")
    return {"epsMainEdge": f"{eps[0]:.1f}", "epsMainTon": f"{eps[1]:.1f}", "epsMainBot": f"{eps[2]:.1f}"}


def contrastive_tests():
    """Every pre-declared contrastive comparison vs FedAvg+DP, with the Holm family it belonged to."""
    rows = []
    fam = json.load(open("reports/followup_decision.json"))
    for r in fam:
        if r["metric"] != "auc":
            continue
        name = ("Every round" if r["variant"] == "fed_cssl_dp_s1" else
                f"Warm-up {r['variant'].split('_w')[1].split('_')[0]}")
        rows.append((name, f"{100 * r['lf']:g}\\%", r["dataset"], 10, r["diff"], r["p_holm"], "Follow-up (48)"))
    conf = json.load(open("reports/confirmatory_decision.json"))
    for r in conf:
        if r["metric"] == "auc":
            rows.append(("Warm-up 5", "5\\%", r["dataset"], 30, r["diff"], r["p_holm"], "Confirmatory (3)"))
    lines = [f"{n} & {lf} & {NAMES[ds]} & {k} & {d:+.4f} & {pfmt(p)} & {fam_} \\\\"
             for n, lf, ds, k, d, p, fam_ in rows]
    write("tab_contrastive_tests", "\n".join(lines) + "\n")


def public_random():
    rows = []
    family = []
    for frac in ("0.05", "0.2"):
        for ds in DATASETS:
            root = f"outputs_public_confirm/{ds}_rand{frac}"
            r200 = range(200, 210)
            pub = json.load(open("reports/public_only_baseline.json"))[f"{ds}_rand{frac}"]
            for t in (3, 8):
                sc = vals(seeds(root, f"scratch_eps{t}", r200), "auc")
                ps = vals(seeds(root, f"pub_sup_eps{t}", r200), "auc")
                family.append(stats.ttest_rel(ps, sc).pvalue)
                rows.append([f"{100 * float(frac):g}\\%", NAMES[ds], t, f"{pub['auc']:.4f}", f"{sc.mean():.4f}",
                             f"{ps.mean():.4f}", f"{vals(seeds(root, 'fedavg', r200), 'auc').mean():.4f}",
                             f"{(ps - sc).mean():+.4f}"])
    # Holm over the 14-test family declared in PREDECLARED_public_confirmatory.md (12 random + 2 source-IP).
    for t in (3, 8):
        root = "outputs_public_confirm/toniot_srcip0.2"
        family.append(stats.ttest_rel(vals(seeds(root, f"pub_sup_eps{t}", range(200, 210)), "auc"),
                                      vals(seeds(root, f"scratch_eps{t}", range(200, 210)), "auc")).pvalue)
    adj = holm(np.array(family))
    lines = [" & ".join(map(str, r)) + f" & {pfmt(a)} \\\\" for r, a in zip(rows, adj[:len(rows)])]
    write("tab_public_random", "\n".join(lines) + "\n")


def public_srcip():
    r300 = range(300, 310)
    family, rows = [], []
    for ds in DATASETS:
        root = f"outputs_public_srcip/{ds}"
        po = vals(seeds(root, "public_only", r300), "auc")
        npv = vals(seeds(root, "fedavg", r300), "auc")
        for t in (3, 8):
            sc = vals(seeds(root, f"scratch_eps{t}", r300), "auc")
            ps = vals(seeds(root, f"pub_sup_eps{t}", r300), "auc")
            family += [stats.ttest_rel(ps, po).pvalue, stats.ttest_rel(ps, sc).pvalue]
            rows.append([NAMES[ds], t, f"{po.mean():.4f}", f"{sc.mean():.4f}", f"{ps.mean():.4f}", f"{npv.mean():.4f}",
                         f"{(ps - po).mean():+.4f}", f"{(ps - sc).mean():+.4f}"])
    adj = holm(np.array(family))
    lines = [" & ".join(map(str, r)) + f" & {pfmt(adj[2 * i])} & {pfmt(adj[2 * i + 1])} \\\\"
             for i, r in enumerate(rows)]
    write("tab_public_srcip", "\n".join(lines) + "\n")


def accounting_example():
    """Per-client accounting for one representative run (Edge-IIoTset, source-IP pool, pub_sup, ε = 3, seed 300)."""
    r = json.load(open("outputs_public_srcip/edgeiiot/pub_sup_eps3/seed_300.json"))
    lines = []
    for k, c in sorted(r["clients"].items(), key=lambda kv: int(kv[0])):
        if not c["dp_steps"]:
            lines.append(f"{int(k) + 1} & {c['n_labeled']:,} & -- & {c['rounds_selected']} & 0 & -- & -- \\\\")
            continue
        lines.append(f"{int(k) + 1} & {c['n_labeled']:,} & {c['sample_rate']:.4f} & {c['rounds_selected']} & "
                     f"{c['dp_steps']:,} & {c['eps_rdp']:.2f} & {c['eps_prv']:.2f} \\\\")
    write("tab_accounting", "\n".join(lines) + "\n")
    return {"accSigma": f"{r['sigma']:.3f}"}


if __name__ == "__main__":
    leakage()
    split_diag()
    values = main_grid()
    contrastive_tests()
    public_random()
    public_srcip()
    values.update(accounting_example())
    # Inline values used in running text and captions, as macros (safe in moving arguments).
    write("values", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
    print("tables written to", OUT)
