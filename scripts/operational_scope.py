"""Precision at a simulated 1% attack rate for EVERY corrected public-data setting, from the stored per-seed recall and
FPR (exact float32 decisions made at run time): per seed pi*TPR / (pi*TPR + (1-pi)*FPR), then the mean over seeds
(the 'mean over seeds' definition of Table 11). Writes reports/final_freeze/operational_scope.json.
    python scripts/operational_scope.py
"""
import glob
import json
import os

import numpy as np

PI = 0.01
SETTINGS = {"random 5%": ("outputs_public_confirm_v2", "{ds}_rand0.05", range(200, 210)),
            "random 20%": ("outputs_public_confirm_v2", "{ds}_rand0.2", range(200, 210)),
            "other machines": ("outputs_public_srcip_v2", "{ds}", range(300, 310))}
METHODS = {"scratch_eps3": "DP scratch", "pub_sup_eps3": "Public + DP", "scratch_eps8": "DP scratch (eps 8)",
           "pub_sup_eps8": "Public + DP (eps 8)", "public_only": "Public only", "fedavg": "Non-private"}
PRIVATE = {"scratch_eps3", "pub_sup_eps3", "scratch_eps8", "pub_sup_eps8"}
rows = []
for sname, (root, pat, seeds) in SETTINGS.items():
    for ds in ("edgeiiot", "toniot", "botiot"):
        for m, label in METHODS.items():
            rs = [json.load(open(f"{root}/{pat.format(ds=ds)}/{m}/seed_{s}.json")) for s in seeds]
            prec = [PI * r["recall"] / (PI * r["recall"] + (1 - PI) * r["fpr"]) if r["recall"] + r["fpr"] > 0 else 0.0
                    for r in rs]
            rows.append({"setting": sname, "dataset": ds, "method": m, "label": label, "private": m in PRIVATE,
                         "prec01_mean": float(np.mean(prec)), "auc": float(np.mean([r["auc"] for r in rs]))})
out = {"rows": rows}
for scope, keep in (("all public-data settings", lambda r: True),
                    ("Table 11 settings (random 5%, other machines; eps 3)",
                     lambda r: r["setting"] != "random 20%" and r["method"] in ("scratch_eps3", "pub_sup_eps3"))):
    out[scope] = {ds: max(r["prec01_mean"] for r in rows if r["private"] and r["dataset"] == ds and keep(r))
                  for ds in ("edgeiiot", "toniot", "botiot")}
json.dump(out, open("reports/final_freeze/operational_scope.json", "w"), indent=1)
for k in ("all public-data settings", "Table 11 settings (random 5%, other machines; eps 3)"):
    print(k, {d: round(v, 3) for d, v in out[k].items()})
for r in rows:
    if r["dataset"] == "botiot" and r["private"]:
        print(r["setting"], r["method"], round(r["prec01_mean"], 3))
