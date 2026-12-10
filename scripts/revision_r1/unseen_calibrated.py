"""Revision R1, Part B1 (reporting correction of 2026-12-10): calibrated-threshold results for the unseen-host
evaluation, from the stored per-record scores (results/machine_disjoint/runs, seeds 500-504, the pre-declared seeds).
No model is retrained. The calibration half V and evaluation half T are halves of each outer split's test set,
i.e. both contain traffic of the held-out hosts (the threshold is fitted on labeled traffic of the held-out population).
Precision at a simulated attack rate is defined as 0 when a model raises no alert (TPR = FPR = 0); such runs are
counted separately.
Writes reports/revision_r1/unseen_calibrated.json"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "revision_r1"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "machine_disjoint"))
os.chdir(ROOT)
import stats as S  # noqa: E402
from split import MANIFEST, load_pooled, partition_indices  # noqa: E402

METHODS = {"scratch_eps3": "DP scratch", "pub_sup_eps3": "Public + DP", "public_only": "Public only", "fedavg": "Non-private"}
SEEDS = range(500, 505)


def main():
    man = json.load(open(MANIFEST))["datasets"]
    out = []
    for ds, d in man.items():
        _, yall, g, _ = load_pooled(ds)
        for sp in d["splits"]:
            yt = yall[partition_indices(g, sp)["test"]]
            V, T = S.halves(f"md_{ds}_split{sp['k']}")
            for m, label in METHODS.items():
                per = []
                for k in SEEDS:
                    z = np.load(f"results/machine_disjoint/runs/{ds}/split{sp['k']}/{m}/seed_{k}.npz")
                    s = z["scores"].astype(np.float64)
                    t = S.threshold_fpr(s[V], yt[V])
                    pv, pt = (s[V] >= t).astype(int), (s[T] >= t).astype(int)
                    rv, rt = S.rates(yt[V], pv), S.rates(yt[T], pt)
                    per.append(dict(seed=k, threshold=float(t), fpr_cal=rv["fpr"], fpr_eval=rt["fpr"], recall_eval=rt["recall"],
                                    prec_1pct=rt["prec_at_1pct"], alerts_eval=int(pt.sum()), auc_eval=float(roc_auc_score(yt[T], s[T]))))
                mean = lambda key: float(np.mean([p[key] for p in per]))
                out.append(dict(dataset=ds, split=sp["k"], held_out_attacker=sp["test_major"], method=label,
                                n_eval=int(len(T)), n_eval_attack=int(yt[T].sum()), n_eval_benign=int((yt[T] == 0).sum()),
                                auc_eval=mean("auc_eval"), fpr_cal=mean("fpr_cal"), fpr_eval=mean("fpr_eval"),
                                recall_eval=mean("recall_eval"), prec_1pct=mean("prec_1pct"),
                                runs_without_alerts=int(sum(p["alerts_eval"] == 0 for p in per)), seeds=len(per), runs=per))
    json.dump(out, open("reports/revision_r1/unseen_calibrated.json", "w"), indent=1)
    for r in out:
        print(f"{r['dataset']:6s} s{r['split']} {r['held_out_attacker']:16s} {r['method']:11s} nT {r['n_eval']:5d} ({r['n_eval_attack']} att) "
              f"AUC {r['auc_eval']:.3f} FPRcal {r['fpr_cal']:.4f} FPRev {r['fpr_eval']:.4f} rec {r['recall_eval']:.3f} "
              f"prec1% {r['prec_1pct']:.3f} no-alert runs {r['runs_without_alerts']}/5")


if __name__ == "__main__":
    main()
