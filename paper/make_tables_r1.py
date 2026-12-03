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
    print(json.dumps(values(), indent=1))
