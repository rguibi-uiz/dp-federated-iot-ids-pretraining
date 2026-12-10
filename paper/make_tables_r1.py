"""Tables added in the JCP round-1 revision (reports/PREDECLARED_revision_r1.md). Each table is generated from the
committed analysis outputs in reports/revision_r1/. A table whose inputs do not exist yet is written as a visible
PENDING row; tests/test_manuscript.py fails if any PENDING row reaches the manuscript.

    PYTHONPATH=. python paper/make_tables_r1.py
"""
import json
import os

OUT = "paper/tables"
NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "botiot": "Bot-IoT"}
R = "reports/revision_r1"


def write(name, body):
    """Typeset negative numbers with a true minus sign and print negative zeros as zero."""
    import re
    body = re.sub(r"[-+](0\.0+)(?!\d*[1-9])", r"\1", body)
    body = re.sub(r"(?<![\w\\$\]-])-(?=\d)", "$-$", body)
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/{name}.tex", "w").write(body)


def pending(name, ncol):
    write(name, f"\\multicolumn{{{ncol}}}{{c}}{{PENDING}} \\\\\n")


def operational_calibrated():
    src = f"{R}/operational_calibrated.json"
    if not os.path.exists(src):
        return pending("tab_operational_cal", 11)
    rows, last = [], None
    for r in json.load(open(src)):
        if r["source"] == "machine_disjoint":
            continue
        ds = r["setting"].split("_")[0]
        pool = "random 5\\%" if "rand" in r["setting"] else "other machines"
        first = last != r["setting"]
        if last and first:
            rows.append("\\midrule")
        last = r["setting"]
        label = f"{NAMES[ds]}, {pool}" if first else ""
        cells = []
        for rule in ("0.5", "F", "P"):
            x = r[rule]
            cells.append(f"{x['fpr']:.3f} & {x['recall']:.3f} & {x['prec_at_1pct']:.3f}")
        rows.append(f"{label} & {r['method']} & {r['auc_T']:.4f} & " + " & ".join(cells) + " \\\\")
    write("tab_operational_cal", "\n".join(rows) + "\n")


def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def ssl_tables():
    src = f"{R}/ssl_decision.json"
    if not os.path.exists(src):
        pending("tab_ssl_eps", 7); pending("tab_warmup_cal", 7); pending("tab_main_grid_scarf", 4)
        return
    import numpy as np
    d = json.load(open(src))
    # (1) main comparison at calibrated epsilon: mean AUC; marks from the pre-declared Holm families
    order = ["Contrastive, every round", "Contrastive, warm-up 5", "Masked reconstr., every round",
             "Masked reconstr., warm-up 5", "SCARF, every round", "SCARF, warm-up 5"]
    cell = {}
    for eps in (8, 3):
        for r in d[f"main_eps{eps}"]["family"]:
            t = r["test"]
            mark = "$^{\\uparrow}$" if t["diff"] > 0 and t["p_holm"] < 0.05 else "$^{\\downarrow}$" if t["diff"] < 0 and t["p_holm"] < 0.05 else ""
            cell[(eps, r["dataset"], r["variant"])] = f"{t['a']:.4f}{mark}"
            cell[(eps, r["dataset"], "FedAvg+DP")] = f"{t['b']:.4f}"
    rows = []
    for name in ["FedAvg+DP"] + order:
        rows.append(name + " & " + " & ".join(cell[(eps, ds, name)] for eps in (8, 3) for ds in ("edgeiiot", "toniot", "botiot")) + " \\\\")
        if name == "FedAvg+DP":
            rows.append("\\midrule")
    write("tab_ssl_eps", "\n".join(rows) + "\n")
    # (2) warm-up test: fixed-threshold F1, calibrated F1 (rule F, evaluation half), AUC
    rows = []
    for key, lab in (("sigma1", "$\\sigma=1$"), ("eps8", "$\\varepsilon=8$"), ("eps3", "$\\varepsilon=3$")):
        for i, r in enumerate(d[f"warmup_{key}"]["rows"]):
            f, c, a, b = r["f1"], r["f1_T_ruleF"], r["auc"], r["boot_auc"]
            rows.append(f"{lab if i == 0 else ''} & {NAMES[r['dataset']]} & {r['eps']:.1f} & {f['diff']:+.3f} ({pf(f['p_holm'])}) & "
                        f"{r['f1_T_fixed']['diff']:+.3f} & {c['diff']:+.3f} ({pf(c['p_holm'])}) & {a['diff']:+.4f} ({pf(a['p_holm'])}) & "
                        f"[{b['lo']:+.4f}, {b['hi']:+.4f}] \\\\")
        if key != "eps3":
            rows.append("\\midrule")
    write("tab_warmup_cal", "\n".join(rows) + "\n")
    # (3) SCARF rows for Table 6 (sigma = 1, exploratory)
    rows = []
    for tag, name in (("fed_scarf_dp_s1", "SCARF + DP, every round$^{*}$"), ("fed_scarf_dp_w5_s1", "SCARF + DP, warm-up 5$^{*}$")):
        cells = []
        for ds in ("edgeiiot", "toniot", "botiot"):
            v = [json.load(open(f"results/revision_r1/ssl/{ds}/lf0.2/{tag}/seed_{k}.json"))["auc"] for k in range(10)]
            cells.append(f"{np.mean(v):.4f} $\\pm$ {np.std(v, ddof=1):.4f}")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    write("tab_main_grid_scarf", "\n".join(rows) + "\n")


def tuning_table():
    src = f"{R}/tuning_decision.json"
    if not os.path.exists(src):
        return pending("tab_tuning", 9)
    d = json.load(open(src))
    lab = {"rand0.05": "random 5\\%", "rand0.2": "random 20\\%", "srcip0.2": "other machines"}
    rows, last = [], None
    for r in d["rows"]:
        ds, pool = r["setting"].split("_")
        first = last != r["setting"]
        if last and first:
            rows.append("\\midrule" if ds != last.split("_")[0] or True else "")
        last = r["setting"]
        name = f"{NAMES[ds]}, {lab[pool]}" if first else ""
        lr = lambda x: f"{x[0]:g}/{x[1]:g}"
        rows.append(f"{name} & {r['eps']} & {lr(r['sel_scratch'])} & {lr(r['sel_pub'])} & {r['scratch_default']:.4f} / {r['scratch_tuned']:.4f} & "
                    f"{r['pub_default']:.4f} / {r['pub_tuned']:.4f} & {r['public_only']:.4f} & "
                    f"{r['d_init']['diff']:+.4f} ({pf(r['d_init']['p_holm'])}) & {r['d_private']['diff']:+.4f} ({pf(r['d_private']['p_holm'])}) \\\\")
    write("tab_tuning", "\n".join(rows) + "\n")


def sensitivity_table():
    src = f"{R}/sensitivity.json"
    if not os.path.exists(src):
        return pending("tab_sensitivity", 8)
    lab = {"base": "10 clients, 6 per round (reference)", "K20": "20 clients", "K50": "50 clients",
           "part0.3": "3 of 10 clients per round", "part1.0": "10 of 10 clients per round",
           "feat0.1": "Feature skew, $\\alpha=0.1$", "feat0.5": "Feature skew, $\\alpha=0.5$"}
    rows, last = [], None
    for r in json.load(open(src)):
        if "value" in r:
            continue
        if last and r["dataset"] != last:
            rows.append("\\midrule")
        name = NAMES[r["dataset"]] if r["dataset"] != last else ""
        last = r["dataset"]
        rows.append(f"{name} & {lab[r['config']]} & {r['sigma']:.2f} & {r['scratch']:.4f} & {r['pub']:.4f} & {r['public_only']:.4f} & "
                    f"{r['d_init']['diff']:+.4f} & {r['d_private']['diff']:+.4f} \\\\")
    write("tab_sensitivity", "\n".join(rows) + "\n")


def external_table():
    src = f"{R}/external.json"
    if not os.path.exists(src):
        return pending("tab_external", 10)
    nm = {"nf_toniot_v3": "NF-ToN-IoT", "nf_botiot_v3": "NF-BoT-IoT"}
    rows = []
    order = ["d1_ton_from_bot_0.05", "d1_ton_from_bot_0.2", "ref_ton_self_0.05", "ref_ton_self_0.2",
             "d2_bot_from_ton_0.05", "d2_bot_from_ton_0.2", "ref_bot_self_0.05", "ref_bot_self_0.2"]
    R_ = {r["setting"]: r for r in json.load(open(src))}
    for i, st in enumerate(order):
        r = R_[st]
        if i == 4:
            rows.append("\\midrule")
        src_name = "other dataset" if r["external"] else "same dataset"
        def cell(k):
            t = r[k]
            return f"{t['diff']:+.4f} ({pf(t['p_holm'])})" if r["external"] else f"{t['diff']:+.4f}"
        a = r["auc"]
        rows.append(f"{nm[r['private']] if i % 4 == 0 else ''} & {src_name}, {int(r['frac'] * 100)}\\% & {r['n_public']:,} & {a['public_only']:.4f} & "
                    f"{a['scratch_eps3']:.4f} & {a['pub_sup_eps3']:.4f} & {a['fedavg']:.4f} & {cell('d_init_eps3')} & {cell('d_private_eps3')} & "
                    f"{cell('d_init_eps8')} & {cell('d_private_eps8')} \\\\")
    write("tab_external", "\n".join(rows) + "\n")


def robustness_table():
    src = f"{R}/robustness.json"
    if not os.path.exists(src):
        return pending("tab_robustness", 6)
    rows = [f"{r['family']} & {r['tests']} & {r['significant']} & {r['wilcoxon_agree']} & {r['bootstrap_agree']} & {r['bootstrap_only']} \\\\"
            for r in json.load(open(src))]
    write("tab_robustness", "\n".join(rows) + "\n")


def unseen_calibrated_table():
    src = f"{R}/unseen_calibrated.json"
    if not os.path.exists(src):
        return pending("tab_unseencal", 10)
    rows, last = [], None
    for r in json.load(open(src)):
        key = (r["dataset"], r["split"])
        if last and key != last:
            rows.append("\\midrule")
        first = key != last
        last = key
        lab = (f"{NAMES[r['dataset']]}, split {r['split'] + 1} ({r['held_out_attacker']}); "
               f"{r['n_eval_benign']:,} / {r['n_eval_attack']:,}") if first else ""
        rows.append(f"{lab} & {r['method']} & {r['auc_eval']:.3f} & {r['fpr_cal']:.4f} & {r['fpr_eval']:.4f} & "
                    f"{r['recall_eval']:.3f} & {r['prec_1pct']:.3f} & {r['runs_without_alerts']}/{r['seeds']} \\\\")
    write("tab_unseencal", "\n".join(rows) + "\n")


def values():
    """Numbers quoted in the revised text."""
    v = {}
    src = f"{R}/operational_calibrated.json"
    if os.path.exists(src):
        t = {(r["setting"], r["method"]): r for r in json.load(open(src)) if r["source"] != "machine_disjoint"}
        priv = [r for (s, m), r in t.items() if m in ("DP scratch", "Public + DP")]
        rand = [r for r in priv if "rand" in r["setting"]]
        v["calPmaxPrecEdgeTon"] = max(r["P"]["prec_at_1pct"] for r in priv if r["setting"].split("_")[0] in ("edgeiiot", "toniot"))
        v["calPmaxPrecBot"] = max(r["P"]["prec_at_1pct"] for r in priv if r["setting"].startswith("botiot"))
        v["calPmaxPrecPointOne"] = max(r["P"]["prec_at_01pct"] for r in priv)
        v["calFixedMaxPrecEdgeTon"] = max(r["0.5"]["prec_at_1pct"] for r in priv if r["setting"].split("_")[0] in ("edgeiiot", "toniot"))
        e = t[("edgeiiot_rand0.05", "Public + DP")]
        v["calEdgePubFprFixed"] = e["0.5"]["fpr"]
        v["calEdgePubFprP"] = e["P"]["fpr"]
        v["calEdgePubAlarmsFixed"] = e["0.5"]["alarms_per_day"]["1000000"]
        v["calEdgePubAlarmsP"] = e["P"]["alarms_per_day"]["1000000"]
        v["calEdgePubPrecP"] = e["P"]["prec_at_1pct"]
        v["calEdgePubPrecPointOneP"] = e["P"]["prec_at_01pct"]
        v["calEdgePubRecallP"] = e["P"]["recall"]
    json.dump(v, open(f"{R}/manuscript_values.json", "w"), indent=1)
    return v


if __name__ == "__main__":
    operational_calibrated()
    ssl_tables()
    tuning_table()
    sensitivity_table()
    external_table()
    robustness_table()
    unseen_calibrated_table()
    print(json.dumps(values(), indent=1))
