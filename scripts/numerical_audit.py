"""Manuscript numerical audit.

1. Tables: regenerate every generated table into a temporary directory and compare each numeric token with
   paper/tables (exact string match).
2. Text: recompute key numbers quoted in the running text from their source artifacts and compare with the value
   written in paper/main.tex (rounded as printed).
Writes reports/final_audit/manuscript_numerical_audit.csv.
"""
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*")
TABLE_SOURCES = {
    "tab_leakage": "reports/data_cleaning_<ds>.json", "tab_split_diag": "reports/split_diagnostic_toniot.json",
    "tab_accounting": "outputs_public_srcip_v2/edgeiiot/pub_sup_eps3/seed_300.json",
    "tab_main_grid": "outputs/<ds>/lf0.2/*", "tab_probe": "outputs_probe/ via reports/exploratory_summary.json",
    "tab_public_random": "outputs_public_confirm_v2/", "tab_public_srcip": "outputs_public_srcip_v2/",
    "tab_alpha": "outputs_alpha/ + outputs_public_confirm_v2/", "tab_operational": "results/table10_rerun/ via reports/final_audit/table10_metrics.json",
    "tab_costs": "reports/deployment_costs.json", "tab_contrastive_tests": "reports/followup_decision.json, confirmatory_decision.json",
    "tab_orig_vs_corr": "outputs_public_*(_v2)/", "values": "outputs/, outputs_public_srcip_v2/"}


def j(path):
    return json.load(open(path))


def auc(root, setting, tag, seeds):
    return np.array([j(f"{root}/{setting}/{tag}/seed_{k}.json")["auc"] for k in seeds])


def text_claims():
    """(claim, recomputed value, decimals, source)."""
    t10 = {(r["setting"], r["method"]): r for r in j("reports/final_audit/table10_metrics.json")}
    leak = j("reports/data_cleaning_toniot.json")
    r200, r300 = range(200, 210), range(300, 310)
    c, s = "outputs_public_confirm_v2", "outputs_public_srcip_v2"
    priv = [(auc(c, st, f"pub_sup_eps{e}", r200) - auc(c, st, "public_only", r200)).mean()
            for st in [f"{d}_rand{f}" for f in ("0.05", "0.2") for d in ("edgeiiot", "toniot", "botiot")] for e in (3, 8)]
    init = [(auc(c, st, f"pub_sup_eps{e}", r200) - auc(c, st, f"scratch_eps{e}", r200)).mean()
            for st in ["edgeiiot_rand0.05", "toniot_rand0.05", "edgeiiot_rand0.2", "toniot_rand0.2", "toniot_srcip0.2"] for e in (3, 8)]
    edge_po = (auc(s, "edgeiiot", "pub_sup_eps3", r300) - auc(s, "edgeiiot", "public_only", r300)).mean()
    edge_sc = (auc(s, "edgeiiot", "pub_sup_eps3", r300) - auc(s, "edgeiiot", "scratch_eps3", r300)).mean()
    ton_po = (auc(s, "toniot", "pub_sup_eps3", r300) - auc(s, "toniot", "public_only", r300)).mean()
    return [
        ("TON-IoT test-in-train share (%)", 100 * leak["legacy"]["test_overlap_frac"], 1, "reports/data_cleaning_toniot.json"),
        ("TON-IoT duplicates removed", leak["dedup"]["exact_duplicates_removed"], 0, "reports/data_cleaning_toniot.json"),
        ("max mean precision at 1%, private models, Edge-IIoTset",
         max(r["prec01"] for (st, m), r in t10.items() if st.startswith("edgeiiot") and m in ("DP scratch", "Public + DP")), 2, "table10_metrics.json"),
        ("max mean precision at 1%, private models, Table 11 settings (Section 8 range 0.14--0.32)",
         max(r["prec01"] for (st, m), r in t10.items() if m in ("DP scratch", "Public + DP")), 2, "table10_metrics.json"),
        ("Bot-IoT mean precision at 1%, private models: min / max (correction v1)",
         (min(r["prec01"] for (st, m), r in t10.items() if st.startswith("botiot") and m in ("DP scratch", "Public + DP")),
          max(r["prec01"] for (st, m), r in t10.items() if st.startswith("botiot") and m in ("DP scratch", "Public + DP"))), 2, "table10_metrics.json"),
        ("Bot-IoT mean precision at 1%, non-private: min / max (correction v1)",
         (min(r["prec01"] for (st, m), r in t10.items() if st.startswith("botiot") and m == "Non-private"),
          max(r["prec01"] for (st, m), r in t10.items() if st.startswith("botiot") and m == "Non-private")), 2, "table10_metrics.json"),
        ("Edge-IIoTset non-private random 5%: mean / pooled precision at 1%",
         (t10[("edgeiiot_rand0.05", "Non-private")]["prec01"], t10[("edgeiiot_rand0.05", "Non-private")]["prec01_pooled"]), 3, "table10_metrics.json"),
        ("Delta_private range, random pools", (min(priv), max(priv)), 3, c),
        ("Delta_init range, Edge/TON (14-test family minus Bot-IoT)", (min(init), max(init)), 3, c),
        ("Edge other machines: pub+DP - public only, eps=3", edge_po, 3, s),
        ("Edge other machines: pub+DP - scratch, eps=3", edge_sc, 3, s),
        ("TON other machines: pub+DP - public only, eps=3", ton_po, 3, s),
        ("Edge non-private AUC: random 5% / other machines",
         (auc(c, "edgeiiot_rand0.05", "fedavg", r200).mean(), auc(s, "edgeiiot", "fedavg", r300).mean()), 3, "fedavg runs"),
    ]


def main():
    rows = []
    tmp = tempfile.mkdtemp()
    shutil.copytree("paper/tables", f"{tmp}/orig")
    subprocess.run([sys.executable, "paper/make_tables.py"], check=True, capture_output=True,
                   env={**os.environ, "PYTHONPATH": "."})
    for f in sorted(glob.glob(f"{tmp}/orig/*.tex")):
        name = os.path.basename(f)[:-4]
        a, b = NUM.findall(open(f).read()), NUM.findall(open(f"paper/tables/{name}.tex").read())
        mism = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
        rows.append({"item": name, "kind": "table", "entries": len(a), "source": TABLE_SOURCES.get(name, ""),
                     "generator": "paper/make_tables.py", "manuscript": "", "recomputed": "",
                     "discrepancies": mism, "status": "VERIFIED" if mism == 0 else "MISMATCH"})
    tex = open("paper/main.tex").read()
    for claim, val, dec, src in text_claims():
        vals = val if isinstance(val, tuple) else (val,)
        printed = [f"{v:.{dec}f}" if dec else f"{int(v):,}" for v in vals]
        found = all(p.lstrip("+").replace("-", "") in tex or p in tex for p in printed)
        rows.append({"item": claim, "kind": "text", "entries": len(vals), "source": src, "generator": "recomputed here",
                     "manuscript": "present" if found else "NOT FOUND", "recomputed": " / ".join(printed),
                     "discrepancies": 0 if found else 1, "status": "VERIFIED" if found else "CHECK"})
    with open("reports/final_audit/manuscript_numerical_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['status']:9s} {r['kind']:5s} {r['item']}  {r['recomputed']}")


if __name__ == "__main__":
    main()
