"""Revision R1, Part G: summary of the exploratory client-level DP runs next to the record-level runs of the same
setting (Edge-IIoTset, random 5% public pool, seeds 200-209). Reads stored results only.
Writes reports/revision_r1/client_level.json"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
S = range(200, 210)
ROWS = {"client-level DP, scratch": "results/revision_r1/client_level/scratch/seed_{}.json",
        "client-level DP, public + DP": "results/revision_r1/client_level/pub_sup/seed_{}.json",
        "record-level DP eps8, scratch": "outputs_public_confirm_v2/edgeiiot_rand0.05/scratch_eps8/seed_{}.json",
        "record-level DP eps8, public + DP": "outputs_public_confirm_v2/edgeiiot_rand0.05/pub_sup_eps8/seed_{}.json",
        "public only": "outputs_public_confirm_v2/edgeiiot_rand0.05/public_only/seed_{}.json",
        "non-private": "outputs_public_confirm_v2/edgeiiot_rand0.05/fedavg/seed_{}.json"}


def main():
    out = {}
    for k, path in ROWS.items():
        v = [json.load(open(path.format(s)))["auc"] for s in S]
        out[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
    j = json.load(open("results/revision_r1/client_level/pub_sup/seed_200.json"))
    out["sigma"], out["eps"] = j["sigma"], j["epsilon_client_level"]
    out["participants_mean"] = float(np.mean([np.mean(json.load(open(f"results/revision_r1/client_level/pub_sup/seed_{s}.json"))["participants_per_round"]) for s in S]))
    json.dump(out, open("reports/revision_r1/client_level.json", "w"), indent=1)


if __name__ == "__main__":
    main()
