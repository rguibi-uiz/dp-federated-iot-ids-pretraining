"""Correction v1 (Bot-IoT label leak): numbers quoted in the manuscript about the correction match the artifacts."""
import json
import os

import numpy as np
from scipy import stats

TEX = open("paper/main.tex").read()
T10 = {(r["setting"], r["method"]): r for r in json.load(open("reports/final_audit/table10_metrics.json"))}
OLDNEW = {r["config"]: r for r in json.load(open("reports/botiot_old_vs_corrected.json"))}
PRIV = ("DP scratch", "Public + DP")


def runs(root, ds, lf, m, seeds):
    return [json.load(open(f"{root}/{ds}/lf{lf}/{m}/seed_{s}.json")) for s in seeds]


def test_disclosure_numbers():
    drops = [OLDNEW[c]["auc"]["diff"] for c in OLDNEW if "_dp" in c or "eps" in c]
    assert f"{min(drops):+.3f}" == "-0.035" and f"{max(drops):+.3f}" == "+0.002"
    assert "by $-0.035$ to $+0.002$" in TEX and "from 0.75--0.88 to 0.14--0.32" in TEX
    old_path = "archive/pre_correction/reports/final_audit/table10_metrics.json"   # absent from the public release
    if os.path.exists(old_path):
        old = [r for r in json.load(open(old_path)) if r["setting"].startswith("botiot") and r["method"] in PRIV]
        assert (round(min(r["prec01"] for r in old), 2), round(max(r["prec01"] for r in old), 2)) == (0.75, 0.88)


def test_confirmatory_claims():
    conf = {(r["dataset"], r["metric"]): r for r in json.load(open("reports/confirmatory_decision.json"))}
    assert round(conf[("botiot", "f1")]["diff"], 3) == 0.162 and conf[("botiot", "f1")]["p_holm"] < 0.001
    assert f"{conf[('toniot', 'f1')]['diff']:+.3f}" == "+0.070" and conf[("toniot", "f1")]["p_holm"] < 0.001
    assert round(conf[("botiot", "auc")]["diff"], 3) == -0.002 and conf[("botiot", "auc")]["p_holm"] > 0.05
    assert round(conf[("edgeiiot", "auc")]["diff"], 3) == -0.023 and conf[("edgeiiot", "auc")]["p_holm"] < 0.05
    a = runs("outputs", "botiot", 0.05, "fed_cssl_dp_w5_s1", range(100, 130))
    b = runs("outputs", "botiot", 0.05, "fedavg_dp_s1", range(100, 130))
    assert f'{np.mean([r["recall"] for r in b]):.2f}' == "0.71" and f'{np.mean([r["recall"] for r in a]):.2f}' == "0.84"
    assert stats.ttest_rel([r["pr_auc"] for r in a], [r["pr_auc"] for r in b]).pvalue > 0.05
    assert "raised recall (0.73 to 0.80 and 0.71 to 0.84)" in TEX and "($+0.162$" in TEX


def test_main_grid_bot_claims():
    b = np.array([r["auc"] for r in runs("outputs", "botiot", 0.2, "fedavg_dp_s1", range(10))])
    for m, d, p in (("fed_cssl_dp_s1", "0.013", "0.007"), ("fed_mfr_dp_s1", "0.001", "0.25")):
        a = np.array([r["auc"] for r in runs("outputs", "botiot", 0.2, m, range(10))])
        pv = stats.ttest_rel(a, b).pvalue
        assert f"{-(a - b).mean():.3f}" == d and (f"{pv:.3f}" if pv < 0.01 else f"{pv:.2f}") == p
    assert "on Bot-IoT the losses are 0.013 ($p=0.007$) and 0.001 ($p=0.25$)" in TEX


def test_srcip_and_operational_claims():
    s, p = T10[("botiot", "DP scratch")], T10[("botiot", "Public + DP")]
    assert (round(s["prec01"], 2), round(p["prec01"], 2)) == (0.16, 0.32)
    dec = open("reports/public_srcip_decision_v2.md").read()
    assert "| botiot | 3 | public_only | +0.0071" in dec and "| botiot | 3 | scratch | +0.0056" in dec
    assert "beat both baselines by 0.006--0.007 AUC" in TEX and "(0.16 to 0.32)" in TEX


def test_machine_disjoint_bot_claims():
    c = json.load(open("results/machine_disjoint/summary.json"))["botiot"]["comparisons"]
    i, q = c["eps3/delta_init"]["split_means"], c["eps3/delta_private"]["split_means"]
    assert f"{min(i):+.3f}" in ("-0.000", "+0.000") and f"{max(i):+.3f}" == "+0.096"
    assert f"{min(q):+.3f}" == "-0.001" and f"{max(q):+.3f}" in ("+0.000", "-0.000")
    assert c["eps3/delta_init"]["decision"] == c["eps3/delta_private"]["decision"] == "NOT ESTABLISHED"


def test_confirmatory_table_and_explanation():
    import glob
    conf = {(r["dataset"], r["metric"]): r for r in json.load(open("reports/confirmatory_decision.json"))}
    tab = open("paper/tables/tab_confirm.tex").read()
    for ds, fd, fp, ad, ap in (("toniot", "+0.070", "$<$0.001", "+0.008", "0.104"),
                               ("botiot", "+0.162", "$<$0.001", "-0.002", "0.586"),
                               ("edgeiiot", "+0.012", "0.453", "-0.023", "0.001")):
        tex = lambda x: x.replace("-", "$-$", 1) if x.startswith("-") else x   # revision R1: true minus signs in tables
        assert f"{fd} ({fp}) & {tex(ad)} ({ap})" in tab
        assert f"{conf[(ds, 'f1')]['diff']:+.3f}" == fd and f"{conf[(ds, 'auc')]['diff']:+.3f}" == ad
    assert all("pr_auc" in r for ds in ("edgeiiot", "toniot", "botiot") for m in ("fed_cssl_dp_w5_s1", "fedavg_dp_s1")
               for r in runs("outputs", ds, 0.05, m, range(100, 130)))

    def mean(ds, m, k):   # correction v2 runs store PR-AUC directly
        return np.mean([r[k] for r in runs("outputs", ds, 0.05, m, range(100, 130))])
    a, b = "fed_cssl_dp_w5_s1", "fedavg_dp_s1"
    for ds, rec_txt, fpr_txt, pr_txt in (("toniot", ("0.73", "0.80"), ("0.18", "0.13"), "-0.013"),
                                         ("botiot", ("0.71", "0.84"), ("0.19", "0.11"), "-0.004")):
        assert (f"{mean(ds, b, 'recall'):.2f}", f"{mean(ds, a, 'recall'):.2f}") == rec_txt
        assert (f"{mean(ds, b, 'fpr'):.2f}", f"{mean(ds, a, 'fpr'):.2f}") == fpr_txt
        assert f"{mean(ds, a, 'pr_auc') - mean(ds, b, 'pr_auc'):+.3f}" == pr_txt
    collapsed = lambda m: sum(r["recall"] < 0.2 for r in runs("outputs", "botiot", 0.05, m, range(100, 130)))
    assert (collapsed(b), collapsed(a)) == (6, 0)
    wins = lambda ds: sum(x["f1"] > y["f1"] for x, y in zip(runs("outputs", ds, 0.05, a, range(100, 130)),
                                                            runs("outputs", ds, 0.05, b, range(100, 130))))
    assert (wins("botiot"), wins("toniot")) == (25, 19)
    assert "PR-AUC by $-0.013$ and $-0.004$" in TEX and "higher in 25 of 30 paired seeds (19 of 30 on TON-IoT)" in TEX
