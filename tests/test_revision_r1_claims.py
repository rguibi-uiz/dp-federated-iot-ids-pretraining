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
