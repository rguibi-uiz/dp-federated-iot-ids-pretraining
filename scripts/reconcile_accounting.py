"""Independent recomputation of every stored per-client privacy budget.

For each DP run and client: fresh RDP accountant from (sigma, q, steps), compared with the stored value;
for calibrated runs, the worst-case client is also recomputed with a fresh PRV accountant; the probability
of an empty Poisson batch (1-q)^n is computed from the actual client size.
Writes reports/final_audit/accountant_reconciliation.csv.
"""
import csv
import glob
import json
import math
from multiprocessing import Pool

from opacus.accountants import PRVAccountant, RDPAccountant


def eps(cls, sigma, q, steps, delta):
    acc = cls()
    acc.history = [(sigma, q, steps)]
    return acc.get_epsilon(delta)


def check(path):
    r = json.load(open(path))
    if "epsilon_worst" not in r:
        return []
    rows, worst = [], None
    for k, c in r["clients"].items():
        if not c.get("dp_steps"):
            continue
        n, steps = c["n_labeled"], c["dp_steps"]
        q = c["sample_rate"]  # Opacus executes int(1/q) steps per epoch
        rdp = eps(RDPAccountant, r["sigma"], q, steps, r["delta"])
        row = {"run": path[:-5], "client": k, "n": n, "q": q, "steps": steps,
               "steps_expected": c["rounds_selected"] * int(1 / q), "sigma": r["sigma"],
               "eps_rdp_stored": c["eps_rdp"], "eps_rdp_recomputed": rdp,
               "abs_diff": abs(rdp - c["eps_rdp"]), "target": r.get("target_eps") or "",
               "p_empty_batch": (1 - q) ** n, "eps_prv_stored": c["eps_prv"], "eps_prv_recomputed": ""}
        rows.append(row)
        if worst is None or c["eps_rdp"] > worst["eps_rdp_stored"]:
            worst = row
    if r.get("target_eps") and worst is not None:
        worst["eps_prv_recomputed"] = eps(PRVAccountant, r["sigma"], worst["q"], worst["steps"], r["delta"])
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob("outputs*/**/seed_*.json", recursive=True))
    with Pool(16) as pool:
        rows = [x for part in pool.imap(check, files, chunksize=20) for x in part]
    with open("reports/final_audit/accountant_reconciliation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import numpy as np
    d = np.array([x["abs_diff"] for x in rows])
    steps_ok = all(x["steps"] == x["steps_expected"] for x in rows)
    cal = [x for x in rows if x["target"] != ""]
    over = max(x["eps_rdp_stored"] - x["target"] for x in cal)
    prv = [(x["eps_prv_recomputed"], x["eps_prv_stored"]) for x in cal if x["eps_prv_recomputed"] != ""]
    print(f"client-runs: {len(rows)}; max |RDP stored - recomputed| = {d.max():.2e}; steps == rounds*int(1/q): {steps_ok}")
    print(f"calibrated runs: max (eps_RDP - target) = {over:.2e}; PRV worst-client max |diff| = "
          f"{max(abs(a - b) for a, b in prv):.2e} over {len(prv)} runs")
    print(f"max P(empty batch) per step = {max(x['p_empty_batch'] for x in rows):.3e}")
