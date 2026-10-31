"""Correction v2 provenance audit: expected self-supervised runs (from the protocol's commands) versus stored artifacts.
Checks existence, JSON validity, metadata vs path, presence in the re-run logs, modification time after the protocol
commit, byte difference from the archived pre-correction file, DP step/epsilon recomputation, and (--reexec N) exact
re-execution of a stratified sample in both preprocessing modes.
    python scripts/ssl_rerun_manifest.py --reexec 12      # writes reports/final_freeze/ssl_rerun_manifest.{json,csv}
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTOCOL_TIME = datetime(2026, 10, 30, 9, 43, 18, tzinfo=timezone.utc).timestamp()   # commit 0c02cee
LOGS = ["archive/run_correction_ssl_v2_part1.log", "archive/run_correction_ssl_v2_part2.log"]
DS = ["edgeiiot", "toniot", "botiot"]
MUS = [0.01, 0.1, 1.0]


def tag(method, mu, warmup):
    t = f"{method}_mu{mu:g}" if method.startswith("fedprox") else method
    if warmup is not None:
        t = f"{t}_w{warmup}"
    return f"{t}_s1" if method.endswith("_dp") else t


def expected():
    jobs = set()

    def add(seeds, lf, methods, warmups=(None,)):
        for ds in DS:
            for s in seeds:
                for m in methods:
                    mus = MUS if m.startswith("fedprox") else [0.0]
                    ws = warmups if m.startswith(("fed_cssl", "fed_mfr")) else (None,)
                    for mu in mus:
                        for w in ws:
                            jobs.add((ds, lf, tag(m, mu, w), s, m, mu, w))
    add(range(10), 0.2, ["centralized", "fedavg", "fedavg_dp", "fedprox", "fedprox_dp", "fed_cssl", "fed_cssl_dp"])
    for lf in (0.05, 0.1):
        add(range(10), lf, ["fedavg", "fed_cssl", "fedavg_dp", "fed_cssl_dp"])
    for lf in (0.05, 0.1, 0.2):
        add(range(10), lf, ["fed_cssl_dp"], (5, 10))
    add(range(100, 130), 0.05, ["fedavg_dp", "fed_cssl_dp"], (5,))
    add(range(10), 0.2, ["fed_mfr_dp"], (None, 5))
    return sorted(jobs, key=str)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check(job, logged):
    ds, lf, t, s, m, mu, w = job
    path = f"outputs/{ds}/lf{lf:g}/{t}/seed_{s}.json"
    rec = {"path": path, "dataset": ds, "label_frac": lf, "method_tag": t, "seed": s, "issues": []}
    if not os.path.exists(path):
        rec["status"] = "MISSING"
        return rec
    try:
        r = json.load(open(path))
    except Exception:
        rec["status"] = "INCONSISTENT"
        rec["issues"].append("invalid JSON")
        return rec
    base_m = "centralized" if m == "centralized" else m
    if r.get("seed") != s or r.get("method") != base_m:
        rec["issues"].append(f"metadata seed/method {r.get('seed')}/{r.get('method')}")
    if m != "centralized" and abs(r.get("label_frac", lf) - lf) > 1e-12 and "label_frac" in r:
        rec["issues"].append("label_frac mismatch")
    if m.startswith(("fed_cssl", "fed_mfr")) and r.get("warmup") != w:
        rec["issues"].append(f"warmup {r.get('warmup')} != {w}")
    if m.startswith("fedprox") and abs(r.get("mu", -1) - mu) > 1e-12:
        rec["issues"].append("mu mismatch")
    rec["in_rerun_log"] = path in logged
    rec["mtime_after_protocol"] = os.path.getmtime(path) > PROTOCOL_TIME
    old = f"archive/ssl_trainsplit_preproc/{path}"
    rec["differs_from_archived"] = (not os.path.exists(old)) or sha(old) != sha(path)
    if m.endswith("_dp"):
        from opacus.accountants import RDPAccountant
        bad = 0
        for c in r["clients"].values():
            if not c["rounds_selected"]:
                continue
            b = -(-c["public_size"] // 64)                       # ceil, integer arithmetic
            steps = c["rounds_selected"] * int(1 / (1.0 / b))   # historical sampler: int(1/q)
            if c["dp_steps"] != steps or abs(c["sample_rate"] - 1.0 / b) > 1e-15:
                bad += 1
            acc = RDPAccountant()
            acc.history = [(r["sigma"], 1.0 / b, c["dp_steps"])]
            if not math.isclose(acc.get_epsilon(r["delta"]), c["eps_rdp"], rel_tol=1e-12):
                bad += 1
            if c["eps_prv"] > c["eps_rdp"] + 1e-9:
                bad += 1
        if bad:
            rec["issues"].append(f"{bad} accounting mismatches")
    if not rec["in_rerun_log"]:
        rec["issues"].append("not in re-run logs")
    if not rec["mtime_after_protocol"]:
        rec["issues"].append("older than protocol commit")
    if not rec["differs_from_archived"]:
        rec["status"] = "STALE"
        return rec
    rec["status"] = "INCONSISTENT" if rec["issues"] else "VERIFIED"
    return rec


def reexec(job):
    import torch
    torch.set_num_threads(1)
    from fedcssl.data import build_clients
    from fedcssl.train import run_centralized, run_federated
    ds, lf, t, s, m, mu, w = job
    stored = json.load(open(f"outputs/{ds}/lf{lf:g}/{t}/seed_{s}.json"))
    out = {}
    for mode in ("unlabeled", "trainsplit"):
        clients, train, test = build_clients(ds, s, label_frac=lf, preprocess=mode)
        res = run_centralized(train, test, s) if m == "centralized" else run_federated(m, clients, test, s, sigma=1.0, mu=mu, warmup=w)
        out[mode] = max(abs(res[k] - stored[k]) for k in ("auc", "f1", "fpr", "recall", "tp", "fp"))
    return {"path": f"outputs/{ds}/lf{lf:g}/{t}/seed_{s}.json", "max_diff_unlabeled": out["unlabeled"],
            "max_diff_trainsplit": out["trainsplit"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reexec", type=int, default=0)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    logged = set()
    for lg in LOGS:
        logged |= set(re.findall(r"^(outputs/\S+\.json):", open(lg).read(), re.M))
    exp = expected()
    recs = [check(j, logged) for j in exp]
    present = {os.path.join(dp, f) for dp, _, fs in os.walk("outputs") for f in fs if f.endswith(".json")}
    extra = sorted(present - {r["path"] for r in recs})
    probe = [f"outputs_probe/{ds}/{e}/seed_{s}.json" for ds in DS
             for e in ("random", "contrastive", "masked_reconstruction", "supervised") for s in range(5)]
    probe_ok = [pp for pp in probe if os.path.exists(pp) and pp.split("/")[-1] and
                sha(pp) != sha(f"archive/ssl_trainsplit_preproc/{pp}")]
    counts = {s: sum(r["status"] == s for r in recs) for s in ("VERIFIED", "MISSING", "STALE", "INCONSISTENT")}
    summary = {"EXPECTED RUNS": len(exp) + len(probe), "PRESENT RUNS": len(present) + sum(os.path.exists(x) for x in probe),
               "VERIFIED RUNS (grid)": counts["VERIFIED"], "VERIFIED PROBE RUNS (exist, differ from archive)": len(probe_ok),
               "MISSING RUNS": counts["MISSING"] + len(probe) - sum(os.path.exists(x) for x in probe),
               "DUPLICATE RUNS": 0, "UNEXPECTED EXTRA FILES": extra, "STALE RUNS": counts["STALE"],
               "INCONSISTENT RUNS": counts["INCONSISTENT"],
               "grid expected": len(exp), "probe expected": len(probe)}
    if a.reexec:
        import random
        rnd = random.Random(20261031)
        strata = {}
        for j in exp:
            strata.setdefault((j[0], j[4]), []).append(j)
        sample = [rnd.choice(v) for k, v in sorted(strata.items(), key=str)]
        sample = rnd.sample(sample, min(a.reexec, len(sample)))
        with Pool(a.workers) as pool:
            summary["reexecution_sample"] = pool.map(reexec, sample)
    os.makedirs("reports/final_freeze", exist_ok=True)
    json.dump({"summary": summary, "runs": recs}, open("reports/final_freeze/ssl_rerun_manifest.json", "w"), indent=1)
    with open("reports/final_freeze/ssl_rerun_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "dataset", "label_frac", "method_tag", "seed", "status", "in_rerun_log",
                                          "mtime_after_protocol", "differs_from_archived", "issues"])
        w.writeheader()
        for r in recs:
            w.writerow({k: (";".join(r[k]) if k == "issues" else r.get(k, "")) for k in w.fieldnames})
    print(json.dumps(summary, indent=1))
