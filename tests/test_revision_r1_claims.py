"""Numbers quoted in the round-1 revision text must match the committed analysis outputs
(reports/revision_r1/), and no PENDING table row may reach the manuscript."""
import glob
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "reports", "revision_r1")


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        pytest.skip(f"{name} not produced yet")
    return json.load(open(p))


def test_no_pending_tables_in_manuscript():
    tex = open(os.path.join(ROOT, "paper", "main.tex")).read()
    for f in glob.glob(os.path.join(ROOT, "paper", "tables", "*.tex")):
        name = os.path.splitext(os.path.basename(f))[0]
        if f"tables/{name}.tex" in tex:
            assert "PENDING" not in open(f).read(), f"{name} still pending"


def test_operational_calibration_claims():
    t = {(r["setting"], r["method"]): r for r in load("operational_calibrated.json") if r["source"] != "machine_disjoint"}
    e = t[("edgeiiot_rand0.05", "Public + DP")]
    assert round(e["0.5"]["fpr"], 3) == 0.120 and round(e["P"]["fpr"], 3) == 0.007
    assert round(e["0.5"]["prec_at_1pct"], 3) == 0.085 and round(e["P"]["prec_at_1pct"], 2) == 0.50
    assert round(e["0.5"]["recall"], 2) == 0.74 and round(e["P"]["recall"], 2) == 0.63
    priv = [r for (s, m), r in t.items() if m in ("DP scratch", "Public + DP")]
    rng = lambda ds: (min(r["P"]["prec_at_1pct"] for r in priv if r["setting"].startswith(ds)),
                      max(r["P"]["prec_at_1pct"] for r in priv if r["setting"].startswith(ds)))
    assert tuple(round(x, 2) for x in rng("edgeiiot")) == (0.27, 0.50)
    assert tuple(round(x, 2) for x in rng("toniot")) == (0.19, 0.29)
    assert tuple(round(x, 2) for x in rng("botiot")) == (0.39, 0.64)
    assert max(r["P"]["prec_at_01pct"] for r in priv) < 0.155
    assert 115_000 < e["0.5"]["alarms_per_day"]["1000000"] < 125_000
    assert 6_000 < e["P"]["alarms_per_day"]["1000000"] < 7_000


def test_host_flow_claims():
    h = load("host_flows.json")
    assert [h[d]["setupB"]["max_flows_per_host_median_over_clients"] for d in ("edgeiiot", "toniot", "botiot")] == [1340.5, 717.5, 275.5]
    assert max(h[d]["setupB"]["max_flows_per_host_max"] for d in ("edgeiiot", "toniot", "botiot")) == 9143
    assert [h[d]["setupA"]["max_flows_per_host_median_over_clients"] for d in ("edgeiiot", "toniot", "botiot")] == [265.0, 113.5, 43.0]
    assert h["group_privacy"]["eps3"]["k=5"]["delta"] > 1


def test_unseen_and_client_level_claims():
    u = load("unseen_seeds.json")
    c10 = u["10_seeds"]["toniot"]["comparisons"]
    assert [round(x, 3) for x in c10["eps3/delta_init"]["split_means"]] == [0.077, 0.003, 0.030]
    assert c10["eps3/delta_init"]["decision"] == "POSITIVE" and c10["eps8/delta_init"]["decision"] != "POSITIVE"
    assert round(c10["eps8/delta_init"]["split_means"][1], 3) == -0.007
    assert [round(min(c10["eps3/delta_private"]["split_means"]), 3), round(max(c10["eps3/delta_private"]["split_means"]), 3)] == [-0.159, 0.429]
    assert all(v["decision"] != "POSITIVE" for v in u["10_seeds"]["botiot"]["comparisons"].values())
    assert u["5_seeds"]["toniot"]["comparisons"]["eps3/delta_init"]["decision"] == "NOT ESTABLISHED"
    cl = load("client_level.json")
    assert round(cl["client-level DP, public + DP"]["mean"], 3) == 0.553 and round(cl["client-level DP, public + DP"]["sd"], 3) == 0.043
    assert round(cl["public only"]["mean"], 3) == 0.909 and round(cl["record-level DP eps8, public + DP"]["mean"], 3) == 0.910


def test_tuning_and_ssl_claims():
    t = load("tuning_decision.json")
    assert t["main_claim"] == "CONFIRMED" and t["d_init_significant_gains"] == 14
    rows = {(r["setting"], r["eps"]): r for r in t["rows"]}
    e = rows[("edgeiiot_rand0.05", 3)]
    assert round(e["pub_default"] - e["scratch_default"], 3) == 0.023 and round(e["d_init"]["diff"], 3) == 0.011
    imp = [r["scratch_tuned"] - r["scratch_default"] for r in t["rows"]]
    assert round(min(imp), 3) == 0.001 and round(max(imp), 3) == 0.011
    ch = [r["pub_tuned"] - r["pub_default"] for r in t["rows"]]
    assert round(min(ch), 3) == -0.002 and round(max(ch), 3) == 0.009
    assert round(rows[("edgeiiot_rand0.2", 8)]["d_private"]["diff"], 3) == -0.006 and rows[("edgeiiot_rand0.2", 8)]["d_private"]["p_holm"] < 0.05
    s = load("ssl_decision.json")
    assert s["main_eps8"]["verdict"] == "NOT SUPPORTED" and s["main_eps3"]["verdict"] == "NOT SUPPORTED"
    f8 = {(r["dataset"], r["variant"]): r["test"] for r in s["main_eps8"]["family"]}
    f3 = {(r["dataset"], r["variant"]): r["test"] for r in s["main_eps3"]["family"]}
    assert round(f8[("toniot", "Contrastive, every round")]["diff"], 3) == 0.030
    assert round(f8[("toniot", "Contrastive, warm-up 5")]["diff"], 3) == 0.027
    assert round(f3[("toniot", "Contrastive, warm-up 5")]["diff"], 3) == 0.035
    assert round(f8[("botiot", "SCARF, warm-up 5")]["diff"], 3) == 0.005
    assert round(min(v["diff"] for (d, _), v in f3.items() if d == "edgeiiot"), 3) == -0.066
    cal = [r["f1_T_ruleF"]["diff"] for k in ("warmup_sigma1", "warmup_eps8", "warmup_eps3") for r in s[k]["rows"]]
    assert round(min(cal), 3) == -0.028 and round(max(cal), 3) == 0.005
    assert all(s[k]["verdict"] == "CONFIRMED" for k in ("warmup_sigma1", "warmup_eps8", "warmup_eps3"))


def test_sensitivity_claims():
    rows = [r for r in load("sensitivity.json") if "value" not in r]
    assert all(r["value"] == 0.0 for r in load("sensitivity.json") if "value" in r)
    assert round(min(r["d_init"]["diff"] for r in rows), 3) == 0.015 and round(max(r["d_init"]["diff"] for r in rows), 3) == 0.162
    assert max(abs(r["d_private"]["diff"]) for r in rows) < 0.0015 and all(r["d_private"]["p"] >= 0.05 for r in rows)
    k50 = {r["dataset"]: r for r in rows if r["config"] == "K50"}
    assert round(k50["edgeiiot"]["scratch"], 3) == 0.748 and round(k50["edgeiiot"]["pub"], 3) == 0.910
    assert all(5.5 < r["sigma"] < 6.5 for r in k50.values())


def test_external_claims():
    rows = load("external.json")
    ext = [r for r in rows if r["external"]]
    ref = [r for r in rows if not r["external"]]
    assert round(min(r["auc"]["public_only"] for r in ext), 2) == 0.58 and round(max(r["auc"]["public_only"] for r in ext), 2) == 0.76
    dp = [r[k] for r in ext for k in ("d_private_eps3", "d_private_eps8")]
    assert all(t["p_holm"] < 0.05 and t["diff"] > 0 for t in dp)
    assert round(min(t["diff"] for t in dp), 2) == 0.23 and round(max(t["diff"] for t in dp), 2) == 0.31
    di = [(r["setting"], k, r[k]) for r in ext for k in ("d_init_eps3", "d_init_eps8")]
    sig = sorted((s, k, round(t["diff"], 3)) for s, k, t in di if t["p_holm"] < 0.05)
    assert sig == [("d1_ton_from_bot_0.05", "d_init_eps3", 0.012), ("d2_bot_from_ton_0.2", "d_init_eps8", 0.002)]
    ri = [r[k]["diff"] for r in ref for k in ("d_init_eps3", "d_init_eps8")]
    rp = [r[k]["diff"] for r in ref for k in ("d_private_eps3", "d_private_eps8")]
    assert (round(min(ri), 3), round(max(ri), 3)) == (0.006, 0.062)
    assert (round(min(rp), 3), round(max(rp), 3)) == (-0.006, 0.002)


def test_abstract_ranges():
    t = load("tuning_decision.json")
    d = [r["d_init"]["diff"] for r in t["rows"]]
    assert (round(min(d), 3), round(max(d), 3)) == (0.003, 0.024)
    op = [r for r in load("operational_calibrated.json") if r["source"] != "machine_disjoint" and r["method"] in ("DP scratch", "Public + DP")]
    p = [r["P"]["prec_at_1pct"] for r in op]
    assert (round(min(p), 2), round(max(p), 2)) == (0.19, 0.64)


def test_review_fix_claims():
    t = [r for r in load("operational_calibrated.json") if r["source"] != "machine_disjoint"]
    assert round(max(r[k]["prec_at_01pct"] for r in t for k in ("0.5", "F", "P")), 2) == 0.23
    sc = {(r["setting"], r["method"]): r for r in t}
    assert round(sc[("botiot", "DP scratch")]["P"]["prec_at_1pct"], 2) == 0.39 and round(sc[("botiot", "Public + DP")]["P"]["prec_at_1pct"], 2) == 0.52
    rob = load("robustness.json")
    assert all(r["wilcoxon_agree"] == r["significant"] == r["bootstrap_agree"] for r in rob)
    assert sum(r["bootstrap_only"] for r in rob) == 15


def test_targeted_correction_claims():
    """Numbers added in the targeted correction round of 2026-12-10."""
    u = load("unseen_calibrated.json")
    ton = [r for r in u if r["dataset"] == "toniot" and r["method"] in ("DP scratch", "Public + DP")]
    assert (round(min(r["recall_eval"] for r in ton), 3), round(max(r["recall_eval"] for r in ton), 3)) == (0.0, 0.014)
    assert (round(min(r["prec_1pct"] for r in ton), 3), round(max(r["prec_1pct"] for r in ton), 3)) == (0.0, 0.022)
    assert max(r["runs_without_alerts"] for r in ton) == 4
    bot = [r for r in u if r["dataset"] == "botiot" and r["method"] in ("DP scratch", "Public + DP")
           and not (r["held_out_attacker"] == "192.168.100.148" and r["method"] == "Public + DP")]
    assert (round(min(r["recall_eval"] for r in bot), 2), round(max(r["recall_eval"] for r in bot), 2)) == (0.37, 0.98)
    z = [r for r in u if r["held_out_attacker"] == "192.168.100.148" and r["method"] in ("Public + DP", "Public only")]
    assert all(r["runs_without_alerts"] == 5 for r in z)
    f = load("rule_p_fpr.json")["benchmark"]
    assert f["max_fpr_cal"] <= 0.01 and f["runs"] == 240 and f["exceed"] == 93 and f["exceed"] - f["exceed_without_exact_ties"] == 4
    assert round(f["median_fpr_eval"] * 100, 2) == 0.74 and round(f["max_by_dataset"]["toniot"] * 100, 1) == 2.7
    n = load("netflow_feature_scan.json")
    top = n["nf_botiot_v3"]["top_single_feature_auc"][0]
    assert top["feature"] == "DST_TO_SRC_SECOND_BYTES" and round(top["auc"], 3) == 0.977 and n["exact_vector_overlap"] == 1
    s = load("ssl_decision.json")["warmup_sigma1"]["rows"]
    assert [round(r["f1_T_fixed"]["diff"], 3) for r in s] == [0.012, 0.072, 0.161]


def test_letter_check_claims():
    u = load("rule_p_fpr.json")["unseen"]
    assert u["runs"] == 140 and u["exceed"] == 47 and round(u["max_fpr_eval"] * 100, 1) == 1.7
    assert len(load("robustness.json")) == 10
    s = load("ssl_decision.json")
    edge = {k: [r for r in s[k]["rows"] if r["dataset"] == "edgeiiot"][0]["f1_T_ruleF"] for k in ("warmup_sigma1", "warmup_eps8", "warmup_eps3")}
    assert edge["warmup_sigma1"]["p_holm"] < 0.05 and edge["warmup_eps8"]["p_holm"] < 0.05 and edge["warmup_eps3"]["p_holm"] >= 0.05
    assert all(r["f1_T_ruleF"]["p_holm"] >= 0.05 for k in ("warmup_sigma1", "warmup_eps8", "warmup_eps3") for r in s[k]["rows"] if r["dataset"] == "botiot")
