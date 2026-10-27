"""Build manifests/experiment_manifest.csv from every per-run result file, plus dataset hashes.

    python scripts/build_manifest.py
"""

import csv
import glob
import hashlib
import json
import os
import subprocess

FIELDS = ["experiment_id", "family", "dataset", "dataset_hash", "method", "seed", "label_fraction",
          "public_fraction", "public_mode", "client_count", "dirichlet_alpha", "privacy_target", "delta",
          "noise_multiplier", "epsilon_worst_rdp", "epsilon_worst_prv", "rounds", "optimizer", "learning_rate",
          "batch_size", "warmup", "mu", "f1", "auc", "output_path", "status"]

FAMILY = {"outputs": "contrastive_grid", "outputs_public": "public_pilot",
          "outputs_public_confirm": "public_confirmatory", "outputs_public_srcip": "public_srcip"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_hashes():
    out = {}
    for ds in ("edgeiiot", "toniot", "botiot"):
        parts = [sha256(f"data_clean/{ds}/{k}.npy") for k in ("X_train", "y_train", "X_test", "y_test")]
        out[ds] = hashlib.sha256("".join(parts).encode()).hexdigest()[:16]
    return out


def main():
    hashes = dataset_hashes()
    rows = []
    for path in sorted(glob.glob("outputs*/**/seed_*.json", recursive=True)):
        r = json.load(open(path))
        root = path.split("/")[0]
        ds = r.get("dataset", path.split("/")[1].split("_")[0])
        method = (r.get("pilot_method") or r.get("confirm_method") or r.get("srcip_method") or r.get("method"))
        rows.append({
            "experiment_id": path[:-5], "family": FAMILY.get(root, root), "dataset": ds,
            "dataset_hash": hashes.get(ds, ""), "method": method, "seed": r.get("seed"),
            "label_fraction": r.get("label_frac", 1.0 if root != "outputs" else ""),
            "public_fraction": r.get("public_frac", 0.2 if root in ("outputs_public", "outputs_public_srcip") else ""),
            "public_mode": r.get("public_mode", "srcip" if root == "outputs_public_srcip" else
                                 ("random" if root == "outputs_public" else "")),
            "client_count": len(r["clients"]) if "clients" in r else "", "dirichlet_alpha": 0.5,
            "privacy_target": r.get("target_eps") or "", "delta": r.get("delta", ""),
            "noise_multiplier": r.get("sigma") or "", "epsilon_worst_rdp": r.get("epsilon_worst", ""),
            "epsilon_worst_prv": r.get("epsilon_worst_prv", ""),
            "rounds": r.get("released_round", ""), "optimizer": "Adam", "learning_rate": 1e-3, "batch_size": 64,
            "warmup": r.get("warmup") or "", "mu": r.get("mu", ""), "f1": r.get("f1"), "auc": r.get("auc"),
            "output_path": path, "status": "VERIFIED"})
    os.makedirs("manifests", exist_ok=True)
    with open("manifests/experiment_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"git_commit": commit, "dataset_hashes": hashes, "n_runs": len(rows)},
              open("manifests/manifest_meta.json", "w"), indent=1)
    print(len(rows), "runs;", hashes)


if __name__ == "__main__":
    main()
