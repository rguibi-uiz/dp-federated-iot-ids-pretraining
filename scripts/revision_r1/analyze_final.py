"""Revision R1: Part F1 (sensitivity, exploratory) and Part D (external public data, pre-declared Holm family of 16).
Writes reports/revision_r1/sensitivity.json and external.json (+ .md)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "revision_r1"))
os.chdir(ROOT)
import stats as S  # noqa: E402


def sensitivity():
    import sensitivity as se
    out = []
    for ds in se.DATASETS:
        po = [json.load(open(f"outputs_public_confirm_v2/{ds}_rand0.05/public_only/seed_{s}.json"))["auc"] for s in se.SEEDS]
        for cfg in se.CONFIGS:
            sc = [json.load(open(f"results/revision_r1/sensitivity/{ds}/{cfg}/scratch/seed_{s}.json")) for s in se.SEEDS]
            pu = [json.load(open(f"results/revision_r1/sensitivity/{ds}/{cfg}/pub_sup/seed_{s}.json")) for s in se.SEEDS]
            a, b = [r["auc"] for r in pu], [r["auc"] for r in sc]
            out.append(dict(dataset=ds, config=cfg, scratch=float(np.mean(b)), scratch_sd=float(np.std(b, ddof=1)),
                            pub=float(np.mean(a)), pub_sd=float(np.std(a, ddof=1)), public_only=float(np.mean(po)),
                            sigma=float(np.mean([r["sigma"] for r in pu])), d_init=S.paired(a, b), d_private=S.paired(a, po)))
        # reproduction check of the base configuration against the stored corrected runs
        ref = [json.load(open(f"outputs_public_confirm_v2/{ds}_rand0.05/scratch_eps3/seed_{s}.json"))["auc"] for s in se.SEEDS]
        new = [json.load(open(f"results/revision_r1/sensitivity/{ds}/base/scratch/seed_{s}.json"))["auc"] for s in se.SEEDS]
        out.append(dict(dataset=ds, config="base_reproduction_max_abs_diff", value=float(np.max(np.abs(np.array(ref) - new)))))
    json.dump(out, open("reports/revision_r1/sensitivity.json", "w"), indent=1)
    for r in out:
        if "value" in r:
            print(r["dataset"], r["config"], r["value"])
        else:
            print(f"{r['dataset']:9s} {r['config']:8s} sigma {r['sigma']:.2f} scratch {r['scratch']:.4f} pub {r['pub']:.4f} po {r['public_only']:.4f} "
                  f"dinit {r['d_init']['diff']:+.4f} p {r['d_init']['p']:.3g} dpriv {r['d_private']['diff']:+.4f} p {r['d_private']['p']:.3g}")


def external():
    import netflow_run as N
    from netflow_run import OUT, SEEDS, SETTINGS
    rows = []
    for st, (priv, pub, frac) in SETTINGS.items():
        _, y, _, te = N.private_split(priv)
        yt = y[te]
        J = lambda m: [json.load(open(f"{OUT}/{st}/{m}/seed_{s}.json")) for s in SEEDS]
        Z = lambda m: [np.load(f"{OUT}/{st}/{m}/seed_{s}.npz")["scores"].astype(np.float64) for s in SEEDS]
        auc = {m: [r["auc"] for r in J(m)] for m in ("public_only", "fedavg", "scratch_eps3", "scratch_eps8", "pub_sup_eps3", "pub_sup_eps8")}
        r = dict(setting=st, private=priv, public=pub, frac=frac, external=pub != "self",
                 n_public=J("public_only")[0]["n_public"], n_private=J("scratch_eps3")[0]["n_private"], n_test=len(yt),
                 auc={m: float(np.mean(v)) for m, v in auc.items()}, auc_sd={m: float(np.std(v, ddof=1)) for m, v in auc.items()})
        for e in (3, 8):
            r[f"d_init_eps{e}"] = S.paired(auc[f"pub_sup_eps{e}"], auc[f"scratch_eps{e}"])
            r[f"d_private_eps{e}"] = S.paired(auc[f"pub_sup_eps{e}"], auc["public_only"])
            r[f"boot_d_init_eps{e}"] = S.hierarchical_bootstrap(Z(f"pub_sup_eps{e}"), Z(f"scratch_eps{e}"), yt, "auc")
            r[f"boot_d_private_eps{e}"] = S.hierarchical_bootstrap(Z(f"pub_sup_eps{e}"), Z("public_only"), yt, "auc")
        rows.append(r)
    fam = [(r, k) for r in rows if r["external"] for k in ("d_init_eps3", "d_init_eps8", "d_private_eps3", "d_private_eps8")]
    for (r, k), p in zip(fam, S.holm([r[k]["p"] for r, k in fam])):
        r[k]["p_holm"] = float(p)
    json.dump(rows, open("reports/revision_r1/external.json", "w"), indent=1)
    for r in rows:
        print(f"{r['setting']:22s} pub {r['n_public']:5d} priv {r['n_private']:6d} | " + " ".join(f"{m} {v:.4f}" for m, v in r["auc"].items()))
        for k in ("d_init_eps3", "d_init_eps8", "d_private_eps3", "d_private_eps8"):
            t = r[k]
            print(f"    {k:15s} {t['diff']:+.4f} p {t['p']:.3g} holm {t.get('p_holm', float('nan')):.3g} boot [{r['boot_'+k]['lo']:+.4f}, {r['boot_'+k]['hi']:+.4f}]")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("sensitivity", "both"):
        sensitivity()
    if which in ("external", "both"):
        external()
