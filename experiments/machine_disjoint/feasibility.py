"""Stage 1 feasibility audit (no training): source-IP group structure of the cleaned benchmarks
and, from the raw CSVs, attack families per source IP and duplicates shared across source IPs.

    python experiments/machine_disjoint/feasibility.py
Writes results/machine_disjoint/feasibility.json
"""
import glob
import json
import os

import numpy as np
import pandas as pd

RAW = os.environ.get("FEDCSSL_RAW_ROOT", "data/raw")
RAW_SPEC = {  # file pattern, source-IP column, binary label column, attack-family column
    "edgeiiot": (os.path.join(RAW, "Edge-IIoTset dataset", "Selected dataset for ML and DL", "ML-EdgeIIoT-dataset.csv"),
                 "ip.src_host", "Attack_label", "Attack_type"),
    "toniot": (os.path.join(RAW, "toniots", "train_test_network.csv"), "src_ip", "label", "type"),
    "botiot": (os.path.join(RAW, "bot_iot_full", "*.csv"), "saddr", "attack", "category"),
}


def clean_groups(d):
    g = np.concatenate([np.load(f"data_clean/{d}/g_train.npy"), np.load(f"data_clean/{d}/g_test.npy")])
    y = np.concatenate([np.load(f"data_clean/{d}/y_train.npy"), np.load(f"data_clean/{d}/y_test.npy")])
    t = pd.DataFrame({"g": g, "y": y}).groupby("g").y.agg(rows="count", attack="sum")
    t["benign"] = t.rows - t.attack
    t = t.sort_values("rows", ascending=False)
    n = len(y)
    return {
        "rows": int(n), "benign_rows": int((y == 0).sum()), "attack_rows": int((y == 1).sum()),
        "groups": int(len(t)), "benign_containing": int((t.benign > 0).sum()),
        "attack_containing": int((t.attack > 0).sum()), "mixed": int(((t.benign > 0) & (t.attack > 0)).sum()),
        "groups_ge_100_rows": int((t.rows >= 100).sum()), "singleton_groups": int((t.rows == 1).sum()),
        "largest_group_share": float(t.rows.iloc[0] / n),
        "top_groups": [{"ip": ip, "rows": int(r.rows), "benign": int(r.benign), "attack": int(r.attack)}
                       for ip, r in t.head(20).iterrows()],
        "attack_groups": [{"ip": ip, "rows": int(r.rows), "benign": int(r.benign), "attack": int(r.attack)}
                          for ip, r in t[t.attack > 0].sort_values("attack", ascending=False).head(15).iterrows()],
    }


def raw_families(d):
    pattern, gcol, lcol, fcol = RAW_SPEC[d]
    files = sorted(glob.glob(pattern))
    parts = []
    for f in files:
        df = pd.read_csv(f, usecols=lambda c: c.strip() in (gcol, lcol, fcol), low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        parts.append(df.groupby([gcol, lcol, fcol]).size())
    s = pd.concat(parts).groupby(level=[0, 1, 2]).sum()
    att = s.xs(1, level=1) if 1 in s.index.get_level_values(1) else s.iloc[:0]
    fam = att.unstack(fill_value=0)
    top = fam.loc[fam.sum(1).sort_values(ascending=False).index[:10]]
    return {"raw_files": len(files),
            "attack_families_by_top_attack_source": {str(ip): {k: int(v) for k, v in row.items() if v}
                                                     for ip, row in top.iterrows()}}


if __name__ == "__main__":
    out = {d: {"clean": clean_groups(d), "raw": raw_families(d)} for d in RAW_SPEC}
    os.makedirs("results/machine_disjoint", exist_ok=True)
    with open("results/machine_disjoint/feasibility.json", "w") as f:
        json.dump(out, f, indent=1)
    for d, r in out.items():
        c = r["clean"]
        print(d, {k: c[k] for k in ("rows", "groups", "benign_containing", "attack_containing", "mixed",
                                    "groups_ge_100_rows", "singleton_groups")})
        for ip, fam in r["raw"]["attack_families_by_top_attack_source"].items():
            print("   ", ip, fam)
