"""Revision R1, Part E (R1.6): for every pre-declared family with stored per-record scores, agreement of the paired
t-test (Holm) with the Wilcoxon signed-rank test and with the hierarchical bootstrap over seeds and test records.
Writes reports/revision_r1/robustness.json"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "revision_r1"))
os.chdir(ROOT)
import stats as S  # noqa: E402


def comparisons_from_runs(root, pairs, seeds, ds_of, npy=True):
    out = []
    for key, a, b in pairs:
        ds = ds_of(key)
        y = np.load(f"data_clean/{ds}/y_test.npy")
        A = [json.load(open(f"{root}/{key}/{a}/seed_{s}.json"))["auc"] for s in seeds]
        B = [json.load(open(f"{root}/{key}/{b}/seed_{s}.json"))["auc"] for s in seeds]
        sa = [np.load(f"{root}/{key}/{a}/seed_{s}_scores.npy").astype(np.float64) for s in seeds]
        sb = [np.load(f"{root}/{key}/{b}/seed_{s}_scores.npy").astype(np.float64) for s in seeds]
        t = S.paired(A, B)
        t["boot"] = S.hierarchical_bootstrap(sa, sb, y, "auc")
        out.append(t)
    for t, p in zip(out, S.holm([t["p"] for t in out])):
        t["p_holm"] = float(p)
    return out


def summarize(name, tests, note=""):
    sig = [t for t in tests if t["p_holm"] < 0.05]
    agree_w = sum(1 for t in sig if t["p_wilcoxon"] < 0.05)
    agree_b = sum(1 for t in sig if (t["diff"] > 0 and t["boot"]["lo"] > 0) or (t["diff"] < 0 and t["boot"]["hi"] < 0))
    extra_b = sum(1 for t in tests if t["p_holm"] >= 0.05 and (t["boot"]["lo"] > 0 or t["boot"]["hi"] < 0))
    return dict(family=name, tests=len(tests), significant=len(sig), wilcoxon_agree=agree_w, bootstrap_agree=agree_b,
                bootstrap_only=extra_b, note=note)


def main():
    rows = []
    # original public-pretraining family (corrected preprocessing, default hyperparameters), 14 tests
    from run_public_confirm import SEEDS as PS, SETTINGS as PSET
    pairs = [(st, f"pub_sup_eps{e}", f"scratch_eps{e}") for st in PSET for e in (3, 8)]
    rows.append(summarize("Public vs.\\ scratch (Table~\\ref{tab:public})", comparisons_from_runs("outputs_public_confirm_v2", pairs, PS, lambda k: k.split("_")[0])))
    # source-IP family, 12 tests
    from run_public_srcip import DATASETS as SD, SEEDS as SS
    pairs = [(ds, f"pub_sup_eps{e}", ref if ref == "public_only" else f"scratch_eps{e}") for ds in SD for e in (3, 8) for ref in ("public_only", "scratch")]
    rows.append(summarize("Other machines vs.\\ public only and scratch (Table~\\ref{tab:srcip})", comparisons_from_runs("outputs_public_srcip_v2", pairs, SS, lambda k: k)))
    # revision families
    d = json.load(open("reports/revision_r1/ssl_decision.json"))
    for key, lab in (("warmup_sigma1", "$\\sigma=1$"), ("warmup_eps8", "$\\varepsilon=8$"), ("warmup_eps3", "$\\varepsilon=3$")):
        f1 = [dict(r["f1"], boot=r["boot_f1"]) for r in d[key]["rows"]]
        auc = [dict(r["auc"], boot=r["boot_auc"]) for r in d[key]["rows"]]
        cal = [dict(r["f1_T_ruleF"], boot=r["boot_f1_T_ruleF"]) for r in d[key]["rows"]]
        rows.append(summarize(f"Warm-up vs.\\ FedAvg+DP, {lab} (Table~\\ref{{tab:warmupcal}})", f1 + auc + cal))
    for e in (8, 3):
        rows.append(summarize(f"Self-supervised vs.\\ FedAvg+DP, $\\varepsilon={e}$ (Table~\\ref{{tab:ssleps}})",
                              [dict(r["test"], boot=r["boot"]) for r in d[f"main_eps{e}"]["family"]]))
    t = json.load(open("reports/revision_r1/tuning_decision.json"))
    rows.append(summarize("Tuned: public vs.\\ scratch (Table~\\ref{tab:tuning})", [dict(r["d_init"], boot=r["boot_d_init"]) for r in t["rows"]]))
    rows.append(summarize("Tuned: public vs.\\ public only (Table~\\ref{tab:tuning})", [dict(r["d_private"], boot=r["boot_d_private"]) for r in t["rows"]]))
    ex = [r for r in json.load(open("reports/revision_r1/external.json")) if r["external"]]
    rows.append(summarize("External public data (Table~\\ref{tab:external})",
                          [dict(r[k], boot=r["boot_" + k]) for r in ex for k in ("d_init_eps3", "d_init_eps8", "d_private_eps3", "d_private_eps8")]))
    json.dump(rows, open("reports/revision_r1/robustness.json", "w"), indent=1)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
