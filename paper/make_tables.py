"""Paper tables (LaTeX), computed from reports/ and the run outputs. Run from the repo root:

    PYTHONPATH=. python paper/make_tables.py

Public-pretraining tables use the corrected re-execution (public-only preprocessing,
outputs_public_*_v2); the original runs appear only in tab_orig_vs_corr.
"""

import json
import os

import numpy as np
from scipy import stats

from evaluate_followup import holm

OUT = "paper/tables"
DATASETS = ["edgeiiot", "toniot", "botiot"]
NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "botiot": "Bot-IoT"}
CONFIRM = [(f"{ds}_rand{f}", ds, f"random {float(f) * 100:g}\\%") for f in ("0.05", "0.2") for ds in DATASETS]
CONFIRM.append(("toniot_srcip0.2", "toniot", "other machines$^{\\dagger}$"))


def vals(paths, metric):
    return np.array([json.load(open(p))[metric] for p in paths])


def seeds(root, tag, rng):
    return [f"{root}/{tag}/seed_{s}.json" for s in rng]


def ms(v, d=4):
    return f"{v.mean():.{d}f} $\\pm$ {v.std(ddof=1):.{d}f}"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, body):
    """Revision R1: true minus signs and no signed zeros in every generated table (formatting only)."""
    import re
    body = re.sub(r"(?<![\w.])[-+](0\.0+)(?![\d]*[1-9])", r"\1", body)
    body = re.sub(r"(?<![\w\\$\]-])-(?=\d)", "$-$", body)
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
               ("fed_cssl_dp_s1", "Contrastive + DP, every round"), ("fed_cssl_dp_w5_s1", "Contrastive + DP, warm-up 5"),
               ("fed_mfr_dp_s1", "Masked reconstr.\\ + DP, every round$^{*}$"),
               ("fed_mfr_dp_w5_s1", "Masked reconstr.\\ + DP, warm-up 5$^{*}$")]
    rows = []
    for tag, label in methods:
        cells = [ms(vals(seeds(f"outputs/{ds}/lf0.2", tag, range(10)), "auc")) for ds in DATASETS]
        if tag == "fedprox_dp_mu1_s1":
            rows.append("\\midrule")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    eps = [vals(seeds(f"outputs/{ds}/lf0.2", "fedavg_dp_s1", range(10)), "epsilon_worst").mean() for ds in DATASETS]
    write("tab_main_grid", "\n".join(rows) + "\n")
    return {"epsMainEdge": f"{eps[0]:.1f}", "epsMainTon": f"{eps[1]:.1f}", "epsMainBot": f"{eps[2]:.1f}"}


def probe():
    p = json.load(open("reports/exploratory_summary.json"))["probe"]
    enc = ("random", "contrastive", "masked_reconstruction", "supervised")
    rows = [f"{NAMES[ds]} & " + " & ".join(f"{p[f'{ds}/{e}']['auc']:.4f} $\\pm$ {p[f'{ds}/{e}']['sd']:.4f}" for e in enc)
            + " \\\\" for ds in DATASETS]
    write("tab_probe", "\n".join(rows) + "\n")


def contrastive_tests():
    rows = []
    for r in json.load(open("reports/followup_decision.json")):
        if r["metric"] != "auc":
            continue
        name = ("Every round" if r["variant"] == "fed_cssl_dp_s1" else
                f"Warm-up {r['variant'].split('_w')[1].split('_')[0]}")
        rows.append((name, f"{100 * r['lf']:g}\\%", r["dataset"], 10, r["diff"], r["p_holm"], "Follow-up (48)"))
    for r in json.load(open("reports/confirmatory_decision.json")):
        if r["metric"] == "auc":
            rows.append(("Warm-up 5", "5\\%", r["dataset"], 30, r["diff"], r["p_holm"], "Confirmatory (3)"))
    write("tab_contrastive_tests", "\n".join(f"{n} & {lf} & {NAMES[ds]} & {k} & {d:+.4f} & {pfmt(p)} & {f} \\\\"
                                             for n, lf, ds, k, d, p, f in rows) + "\n")


def public_random():
    """Corrected R1: the 14-test pre-declared family (12 random-pool rows + 2 TON-IoT source-IP rows)."""
    root, r200 = "outputs_public_confirm_v2", range(200, 210)
    rows, family = [], []
    for setting, ds, pool in CONFIRM:
        po = vals(seeds(f"{root}/{setting}", "public_only", r200), "auc")
        npv = vals(seeds(f"{root}/{setting}", "fedavg", r200), "auc")
        for t in (3, 8):
            sc = vals(seeds(f"{root}/{setting}", f"scratch_eps{t}", r200), "auc")
            ps = vals(seeds(f"{root}/{setting}", f"pub_sup_eps{t}", r200), "auc")
            family.append(stats.ttest_rel(ps, sc).pvalue)
            rows.append([pool, NAMES[ds], t, f"{po.mean():.4f}", f"{sc.mean():.4f}", f"{ps.mean():.4f}",
                         f"{npv.mean():.4f}", f"{(ps - sc).mean():+.4f}", f"{(ps - po).mean():+.4f}"])
    adj = holm(np.array(family))
    lines = [" & ".join(map(str, r)) + f" & {pfmt(a)} \\\\" for r, a in zip(rows, adj)]
    lines.insert(12, "\\midrule")
    write("tab_public_random", "\n".join(lines) + "\n")


def public_srcip():
    root, r300 = "outputs_public_srcip_v2", range(300, 310)
    family, rows = [], []
    for ds in DATASETS:
        po = vals(seeds(f"{root}/{ds}", "public_only", r300), "auc")
        npv = vals(seeds(f"{root}/{ds}", "fedavg", r300), "auc")
        nf = json.load(open(f"{root}/{ds}/public_only/seed_300.json"))["n_features"]
        for t in (3, 8):
            sc = vals(seeds(f"{root}/{ds}", f"scratch_eps{t}", r300), "auc")
            ps = vals(seeds(f"{root}/{ds}", f"pub_sup_eps{t}", r300), "auc")
            family += [stats.ttest_rel(ps, po).pvalue, stats.ttest_rel(ps, sc).pvalue]
            rows.append([NAMES[ds], nf, t, f"{po.mean():.4f}", f"{sc.mean():.4f}", f"{ps.mean():.4f}", f"{npv.mean():.4f}",
                         f"{(ps - po).mean():+.4f}", f"{(ps - sc).mean():+.4f}"])
    adj = holm(np.array(family))
    write("tab_public_srcip", "\n".join(" & ".join(map(str, r)) + f" & {pfmt(adj[2 * i])} & {pfmt(adj[2 * i + 1])} \\\\"
                                        for i, r in enumerate(rows)) + "\n")


def orig_vs_corr():
    """Public + DP, scratch and public-only AUC at ε = 3: original vs corrected preprocessing."""
    base = json.load(open("reports/public_only_baseline.json"))
    groups = [(s, ds, pool, "outputs_public_confirm", "outputs_public_confirm_v2", range(200, 210)) for s, ds, pool in CONFIRM]
    groups += [(ds, ds, "other machines", "outputs_public_srcip", "outputs_public_srcip_v2", range(300, 310)) for ds in DATASETS]
    rows = []
    for s, ds, pool, r1, r2, sd in groups:
        nf1 = json.load(open(f"reports/data_cleaning_{ds}.json"))["num_features"]
        nf2 = json.load(open(f"{r2}/{s}/public_only/seed_{sd[0]}.json"))["n_features"]
        ps1, ps2 = (vals(seeds(f"{r}/{s}", "pub_sup_eps3", sd), "auc").mean() for r in (r1, r2))
        sc1, sc2 = (vals(seeds(f"{r}/{s}", "scratch_eps3", sd), "auc").mean() for r in (r1, r2))
        po1 = (vals(seeds(f"{r1}/{s}", "public_only", sd), "auc").mean() if r1 == "outputs_public_srcip" else base[s]["auc"])
        po2 = vals(seeds(f"{r2}/{s}", "public_only", sd), "auc").mean()
        lbl = "200--209" if r1 == "outputs_public_confirm" else "300--309"
        rows.append(f"{NAMES[ds]}, {pool} & {lbl} & {nf1} / {nf2} & {sc1:.4f} / {sc2:.4f} & {ps1:.4f} / {ps2:.4f} & "
                    f"{po1:.4f} / {po2:.4f} \\\\")
    write("tab_orig_vs_corr", "\n".join(rows) + "\n")


def operational():
    """Audited Table 10 (reports/final_audit/table10_metrics.json, from re-executed runs with exact decisions)."""
    rows, last = [], None
    for r in json.load(open("reports/final_audit/table10_metrics.json")):
        pool = "random 5\\%" if "rand" in r["setting"] else "other machines"
        first = last != r["setting"]
        if last and first:
            rows.append("\\midrule")
        last = r["setting"]
        deg = f"{r['degenerate']}" if r["degenerate"] else "0"
        label = f"{NAMES[r['setting'].split('_')[0]]}, {pool}" if first else ""   # setting printed once per block
        rows.append(f"{label} & {r['method']} & {r['auc']:.4f} & {r['pr_auc']:.4f} & "
                    f"{r['tpr1']:.3f} & {r['fpr']:.3f} & {r['recall']:.3f} & {r['prec01']:.3f} & {r['prec01_pooled']:.3f} & "
                    f"{r['f1_01']:.3f} & {deg} \\\\")
    write("tab_operational", "\n".join(rows) + "\n")


def alpha():
    rows = [f"{r['alpha']} & {r['sigma']:.2f} & {r['scratch_eps3'][0]:.4f} $\\pm$ {r['scratch_eps3'][1]:.4f} & "
            f"{r['pub_sup_eps3'][0]:.4f} $\\pm$ {r['pub_sup_eps3'][1]:.4f} & {r['public_only'][0]:.4f} & "
            f"{r['d_init']:+.4f} & {r['d_private']:+.4f} \\\\" for r in json.load(open("reports/exploratory_summary.json"))["alpha"]]
    write("tab_alpha", "\n".join(rows) + "\n")


def costs():
    c = json.load(open("reports/deployment_costs.json"))
    rows = [f"{NAMES[ds]} & {c[ds]['parameters_total']:,} & {c[ds]['model_size_mb_float32']:.3f} & "
            f"{c[ds]['update_size_kb_float32']:.0f} & {c[ds]['communication_30_rounds_mb']:.0f} & "
            f"{c[ds]['inference_latency_ms_batch1_cpu1']:.3f} & {c[ds]['local_epoch_s_3000_records_plain']:.3f} & "
            f"{c[ds]['local_epoch_s_3000_records_dp']:.3f} & {c[ds]['dp_overhead_factor']:.1f}$\\times$ \\\\" for ds in DATASETS]
    write("tab_costs", "\n".join(rows) + "\n")


def accounting_example():
    """Per-client accounting for one corrected run (Edge-IIoTset, source-IP pool, pub_sup, ε = 3, seed 300)."""
    r = json.load(open("outputs_public_srcip_v2/edgeiiot/pub_sup_eps3/seed_300.json"))
    lines = []
    for k, c in sorted(r["clients"].items(), key=lambda kv: int(kv[0])):
        if not c["dp_steps"]:
            lines.append(f"{int(k) + 1} & {c['n_labeled']:,} & -- & {c['rounds_selected']} & 0 & -- & -- \\\\")
            continue
        lines.append(f"{int(k) + 1} & {c['n_labeled']:,} & {c['sample_rate']:.4f} & {c['rounds_selected']} & "
                     f"{c['dp_steps']:,} & {c['eps_rdp']:.2f} & {c['eps_prv']:.2f} \\\\")
    write("tab_accounting", "\n".join(lines) + "\n")
    return {"accSigma": f"{r['sigma']:.3f}"}


def machine_disjoint():
    """Source-IPv4-disjoint evaluation, TON-IoT, eps = 3 (experiments/machine_disjoint; split means over 5 seeds)."""
    s = json.load(open("results/machine_disjoint/summary.json"))["toniot"]
    man = json.load(open("experiments/machine_disjoint/split_manifest.json"))["datasets"]["toniot"]["splits"]
    c = s["comparisons"]
    rows = []
    for sp in man:
        k, n = sp["k"], sp["counts"]["test"]
        a = lambda m: s["metrics"][f"split{k}/{m}"]["auc"]["mean"]
        rows.append(f"{k + 1} & {sp['test_major']} & {n['benign']:,}; {n['attack']:,} & {a('public_only'):.3f} & "
                    f"{a('scratch_eps3'):.3f} & {a('pub_sup_eps3'):.3f} & {a('fedavg'):.3f} & "
                    f"{c['eps3/delta_init']['split_means'][k]:+.3f} & {c['eps3/delta_private']['split_means'][k]:+.3f} \\\\")
    a = lambda m: s["metrics"][f"all/{m}"]["auc"]["mean"]
    rows.append("\\midrule")
    rows.append(f"Mean & & & {a('public_only'):.3f} & {a('scratch_eps3'):.3f} & {a('pub_sup_eps3'):.3f} & {a('fedavg'):.3f} & "
                f"{c['eps3/delta_init']['mean_over_splits']:+.3f} & {c['eps3/delta_private']['mean_over_splits']:+.3f} \\\\")
    write("tab_machine_disjoint", "\n".join(rows) + "\n")


def botiot_correction():
    """Bot-IoT before and after removing the leaked `subcategory ` column (reports/botiot_old_vs_corrected.json)."""
    rows = {r["config"]: r for r in json.load(open("reports/botiot_old_vs_corrected.json"))}
    sel = [("outputs/botiot/lf0.2/centralized", "Self-supervised grid", "Centralized, all labels"),
           ("outputs/botiot/lf0.2/fedavg", "", "FedAvg, 20\\% labels"),
           ("outputs/botiot/lf0.2/fedavg_dp_s1", "", "FedAvg+DP, 20\\% labels"),
           ("outputs/botiot/lf0.2/fed_cssl_dp_s1", "", "Contrastive + DP every round, 20\\%"),
           ("outputs/botiot/lf0.05/fedavg_dp_s1", "", "FedAvg+DP, 5\\% labels"),
           ("outputs/botiot/lf0.05/fed_cssl_dp_w5_s1", "", "Contrastive warm-up 5 + DP, 5\\%"),
           ("outputs_public_confirm_v2/botiot_rand0.05/public_only", "Random 5\\% public pool", "Public only"),
           ("outputs_public_confirm_v2/botiot_rand0.05/scratch_eps3", "", "Scratch, $\\varepsilon=3$"),
           ("outputs_public_confirm_v2/botiot_rand0.05/pub_sup_eps3", "", "Public + DP, $\\varepsilon=3$"),
           ("outputs_public_confirm_v2/botiot_rand0.05/fedavg", "", "Non-private"),
           ("outputs_public_srcip_v2/botiot/public_only", "Pool from other machines", "Public only"),
           ("outputs_public_srcip_v2/botiot/scratch_eps3", "", "Scratch, $\\varepsilon=3$"),
           ("outputs_public_srcip_v2/botiot/pub_sup_eps3", "", "Public + DP, $\\varepsilon=3$")]
    lines = []
    for cfg, group, name in sel:
        r = rows[cfg]
        if group and lines:
            lines.append("\\midrule")
        lines.append(f"{group} & {name} & {r['n_paired']} & {r['auc']['old']:.4f} & {r['auc']['new']:.4f} & "
                     f"{r['f1']['old']:.3f} & {r['f1']['new']:.3f} \\\\")
    write("tab_botfix", "\n".join(lines) + "\n")


def confirmatory():
    """30-seed contrastive confirmation (seeds 100-129, 5% labels): pre-declared F1/AUC differences with their
    registered Holm p-values (reports/confirmatory_decision.json) and descriptive diagnostics from the stored runs.
    PR-AUC is taken from the stored runs (shown as n/a if any run lacks it)."""
    dec = {(r["dataset"], r["metric"]): r for r in json.load(open("reports/confirmatory_decision.json"))}
    seeds = range(100, 130)
    lines = []
    for ds in DATASETS:
        for m, name in (("fedavg_dp_s1", "FedAvg+DP"), ("fed_cssl_dp_w5_s1", "Warm-up 5")):
            runs = [json.load(open(f"outputs/{ds}/lf0.05/{m}/seed_{s}.json")) for s in seeds]
            cell = lambda v: f"{np.mean(v):.3f} ({np.std(v, ddof=1):.2f})"
            # current (correction v2) runs only; no fallback to artifacts of an earlier pipeline
            pr = [r["pr_auc"] for r in runs] if all("pr_auc" in r for r in runs) else None
            row = [NAMES[ds] if m == "fedavg_dp_s1" else "", name] + [cell([r[k] for r in runs]) for k in ("f1", "recall", "fpr", "auc")]
            row.append(cell(pr) if pr is not None else "n/a")
            if m == "fed_cssl_dp_w5_s1":
                f, a = dec[(ds, "f1")], dec[(ds, "auc")]
                pf = "$<$0.001" if f["p_holm"] < 0.001 else f"{f['p_holm']:.3f}"
                pa = "$<$0.001" if a["p_holm"] < 0.001 else f"{a['p_holm']:.3f}"
                row += [f"{f['diff']:+.3f} ({pf})", f"{a['diff']:+.3f} ({pa})"]
            else:
                row += ["", ""]
            lines.append(" & ".join(row) + " \\\\")
        if ds != DATASETS[-1]:
            lines.append("\\midrule")
    write("tab_confirm", "\n".join(lines) + "\n")


if __name__ == "__main__":
    values = main_grid()
    leakage()
    split_diag()
    probe()
    contrastive_tests()
    public_random()
    public_srcip()
    orig_vs_corr()
    operational()
    alpha()
    costs()
    machine_disjoint()
    confirmatory()
    botiot_correction()
    values.update(accounting_example())
    write("values", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
    print("tables written to", OUT)
