"""Revision R1, Part C (R1.1): selected hyperparameters and the public-pretraining family re-tested with tuned
settings. Writes reports/revision_r1/tuning_decision.json and .md"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "revision_r1"))
os.chdir(ROOT)
import stats as S  # noqa: E402
from run_public_confirm import SEEDS, SETTINGS  # noqa: E402

T = "results/revision_r1/tuning/final"
V2 = "outputs_public_confirm_v2"


def runs(root, setting, name):
    js = [json.load(open(f"{root}/{setting}/{name}/seed_{s}.json")) for s in SEEDS]
    return js


def scores(root, setting, name):
    if root == T:
        return [np.load(f"{root}/{setting}/{name}/seed_{s}.npz")["scores"].astype(np.float64) for s in SEEDS]
    return [np.load(f"{root}/{setting}/{name}/seed_{s}_scores.npy").astype(np.float64) for s in SEEDS]


def main():
    sel = json.load(open("reports/revision_r1/tuning_selection.json"))
    rows = []
    for setting in SETTINGS:
        ds = setting.split("_")[0]
        y = np.load(f"data_clean/{ds}/y_test.npy")
        po = [j["auc"] for j in runs(V2, setting, "public_only")]
        for eps in (3, 8):
            ts, tp = runs(T, setting, f"scratch_eps{eps}"), runs(T, setting, f"pub_sup_eps{eps}")
            ds_, dp_ = runs(V2, setting, f"scratch_eps{eps}"), runs(V2, setting, f"pub_sup_eps{eps}")
            r = dict(setting=setting, eps=eps,
                     sel_scratch=sel[setting][f"scratch_eps{eps}"]["selected"], sel_pub=sel[setting][f"pub_sup_eps{eps}"]["selected"],
                     scratch_default=float(np.mean([j["auc"] for j in ds_])), scratch_tuned=float(np.mean([j["auc"] for j in ts])),
                     pub_default=float(np.mean([j["auc"] for j in dp_])), pub_tuned=float(np.mean([j["auc"] for j in tp])),
                     public_only=float(np.mean(po)))
            r["d_init"] = S.paired([j["auc"] for j in tp], [j["auc"] for j in ts])
            r["d_private"] = S.paired([j["auc"] for j in tp], po)
            r["boot_d_init"] = S.hierarchical_bootstrap(scores(T, setting, f"pub_sup_eps{eps}"), scores(T, setting, f"scratch_eps{eps}"), y, "auc")
            r["boot_d_private"] = S.hierarchical_bootstrap(scores(T, setting, f"pub_sup_eps{eps}"), scores(V2, setting, "public_only"), y, "auc")
            rows.append(r)
    for key in ("d_init", "d_private"):
        for r, p in zip(rows, S.holm([r[key]["p"] for r in rows])):
            r[key]["p_holm"] = float(p)
    main_wins = sum(1 for r in rows if r["eps"] == 3 and r["setting"].endswith("rand0.05")
                    and r["d_init"]["diff"] > 0 and r["d_init"]["p_holm"] < 0.05)
    verdict = "CONFIRMED" if main_wins >= 2 else "NOT CONFIRMED"
    n_pos = sum(1 for r in rows if r["d_init"]["diff"] > 0 and r["d_init"]["p_holm"] < 0.05)
    out = dict(rows=rows, main_claim=verdict, main_wins=main_wins, d_init_significant_gains=n_pos)
    json.dump(out, open("reports/revision_r1/tuning_decision.json", "w"), indent=1)
    L = [f"# Tuned re-test of public pretraining (Holm over 14)\n", f"Main claim with tuned settings: **{verdict}** ({main_wins}/3); significant Δ_init gains: {n_pos}/14\n",
         "| Setting | ε | lr,C scratch | lr,C pub | Scratch def→tuned | Pub+DP def→tuned | Public only | Δ_init tuned (Holm) | boot | Δ_private tuned (Holm) | boot |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = lambda k: f"[{r[k]['lo']:+.4f}, {r[k]['hi']:+.4f}]"
        L.append(f"| {r['setting']} | {r['eps']} | {r['sel_scratch']} | {r['sel_pub']} | {r['scratch_default']:.4f}→{r['scratch_tuned']:.4f} | "
                 f"{r['pub_default']:.4f}→{r['pub_tuned']:.4f} | {r['public_only']:.4f} | {r['d_init']['diff']:+.4f} ({r['d_init']['p_holm']:.3g}) | {b('boot_d_init')} | "
                 f"{r['d_private']['diff']:+.4f} ({r['d_private']['p_holm']:.3g}) | {b('boot_d_private')} |")
    open("reports/revision_r1/tuning_decision.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
