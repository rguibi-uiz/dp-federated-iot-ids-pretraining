"""Numbers quoted in Section 'Generalization to Previously Unseen Source Hosts' match the stored artifacts."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
S = json.load(open(P("results/machine_disjoint/summary.json")))
MAN = json.load(open(P("experiments/machine_disjoint/split_manifest.json")))["datasets"]["toniot"]
TEX = open(P("paper/main.tex")).read()
T = S["toniot"]


def auc(k, m):
    return T["metrics"][f"split{k}/{m}"]["auc"]["mean"]


def test_decisions_and_table_present():
    for eps in (3, 8):
        for c in ("delta_init", "delta_private"):
            assert T["comparisons"][f"eps{eps}/{c}"]["decision"] == "NOT ESTABLISHED"
    assert S["n_runs"] == S["n_expected"] == 210
    assert "\\tabinput{tables/tab_machine_disjoint.tex}" in TEX


def test_quoted_numbers():
    c = T["comparisons"]
    assert f"{min(c['eps3/delta_private']['split_means']):+.3f}" == "-0.209" and "$-0.209$" in TEX
    assert f"{max(c['eps3/delta_private']['split_means']):+.3f}" == "+0.428" and "$+0.428$" in TEX
    assert f"{auc(1, 'public_only'):.3f}" == "0.491"
    d = c["eps3/delta_init"]["split_means"]
    assert d[0] > 0 and d[1] < 0 and d[2] < 0          # improved only when .30 (split 1) held out
    np_ = c["eps3/nonprivate_minus_scratch"]["split_means"]
    assert min(np_) > 0 and f"{min(np_):+.3f}" == "+0.023" and f"{max(np_):+.3f}" == "+0.113"
    assert max(auc(2, m) for m in ("scratch_eps3", "pub_sup_eps3", "scratch_eps8", "pub_sup_eps8", "fedavg")) < 0.70
    assert auc(2, "public_only") > max(auc(2, m) for m in ("scratch_eps3", "pub_sup_eps3", "fedavg"))
    tpr = [T["metrics"][f"split{k}/{m}"]["tpr_at_fpr1"]["mean"] for k in range(3)
           for m in ("public_only", "scratch_eps3", "pub_sup_eps3", "scratch_eps8", "pub_sup_eps8")]
    assert max(tpr) <= 0.04


def test_quoted_shares_and_host_findings():
    excl = MAN["excluded_non_ipv4"]
    assert excl["attack"] == 0 and f"{excl['rows'] / (excl['rows'] + MAN['rows']):.1%}" == "4.6%"
    assert f"{MAN['splits'][0]['share_of_rows']['public']:.3f}" == "0.078"
    cc = MAN["group_class_counts"]
    att = sorted((a for _, a in cc.values()), reverse=True)
    assert round(sum(att[:3]) / sum(att), 2) == 0.94
    shares = []
    for s in MAN["splits"]:
        rest = [g for g in cc if g not in s["majors"] and g not in s["public"]]
        shares.append(sum(cc[g][0] for g in s["test"] if g != s["test_major"]) / sum(cc[g][0] for g in rest))
    assert 0.26 <= min(shares) and max(shares) < 0.345
    g = pd.read_csv(P("results/machine_disjoint/per_group.csv"))
    g = g[g.dataset == "toniot"]
    docker = g[(g.split == 1) & (g.method == "public_only") & g.group.str.startswith("172.17.0.")]
    assert len(docker.group.unique()) == 2 and all(abs(v - 0.80) < 0.006 for v in docker.groupby("group").fpr.mean())
    assert not any(ip.startswith("172.17.") for ip in MAN["splits"][1]["public"])
    h = g[(g.split == 2) & (g.group == "192.168.1.180") & g.method.isin(["scratch_eps3", "pub_sup_eps3", "fedavg"])]
    v = h.groupby("method").fpr.mean()
    assert v.min() >= 0.935 and v.max() < 0.955


def test_comparison_with_random_test_split():
    import glob
    new = [T["metrics"][f"all/{m}"]["auc"]["mean"] for m in ("public_only", "scratch_eps3", "pub_sup_eps3", "fedavg")]
    old = [np.mean([json.load(open(f))["auc"] for f in glob.glob(P(f"outputs_public_srcip_v2/toniot/{m}/seed_*.json"))])
           for m in ("public_only", "scratch_eps3", "pub_sup_eps3", "fedavg")]
    assert f"{min(new):.3f}" == "0.743" and f"{max(new):.3f}" == "0.851"
    assert f"{min(old):.3f}" == "0.937" and f"{max(old):.3f}" == "0.981"
    assert "(0.743 to 0.851 across the four models)" in TEX and "(0.937 to 0.981)" in TEX
