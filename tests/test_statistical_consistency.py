"""Holm adjustment, family sizes, pairing by seed, and agreement with the decision reports."""
import json

import numpy as np
import pytest
from scipy import stats

from evaluate_followup import holm


def test_holm_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # Reference: sorted 0.005,0.01,0.03,0.04 -> 4*0.005, 3*0.01, 2*0.03, 1*0.04, then running max
    expected = {3: 0.02, 0: 0.03, 2: 0.06, 1: 0.06}
    adj = holm(p)
    for i, v in expected.items():
        assert adj[i] == pytest.approx(v)


def test_family_sizes():
    assert len(json.load(open("reports/followup_decision.json"))) == 48
    conf = json.load(open("reports/confirmatory_decision.json"))
    assert sum(r["metric"] == "f1" for r in conf) == 3 and sum(r["metric"] == "auc" for r in conf) == 3


def test_public_confirmatory_family_recomputes():
    from run_public_confirm import SEEDS, SETTINGS
    ps, diffs = [], []
    for s in SETTINGS:
        for t in (3, 8):
            a = [json.load(open(f"outputs_public_confirm/{s}/pub_sup_eps{t}/seed_{k}.json")) for k in SEEDS]
            b = [json.load(open(f"outputs_public_confirm/{s}/scratch_eps{t}/seed_{k}.json")) for k in SEEDS]
            assert [r["seed"] for r in a] == [r["seed"] for r in b]          # paired by seed
            x, y = np.array([r["auc"] for r in a]), np.array([r["auc"] for r in b])
            ps.append(stats.ttest_rel(x, y).pvalue)
            diffs.append((x - y).mean())
    assert len(ps) == 14
    adj = holm(np.array(ps))
    assert all(d > 0 for d in diffs) and all(a < 0.05 for a in adj)   # report: 14/14 gains, CONFIRMED
    assert "CONFIRMED" in open("reports/public_confirmatory_decision.md").read()


def test_confirmatory_contrastive_decision():
    conf = json.load(open("reports/confirmatory_decision.json"))
    f1 = {r["dataset"]: r for r in conf if r["metric"] == "f1"}
    auc = {r["dataset"]: r for r in conf if r["metric"] == "auc"}
    wins = [d for d, r in f1.items() if r["diff"] > 0 and r["p_holm"] < 0.05]
    losses = {d for d, r in auc.items() if r["diff"] < 0 and r["p_holm"] < 0.05}
    # Correction v1 (Bot-IoT label leak): with the leaked column the verdict was NOT CONFIRMED
    # (wins ["toniot"], AUC losses {"edgeiiot", "botiot"}); on the corrected data the unchanged rule confirms it.
    assert sorted(wins) == ["botiot", "toniot"] and losses == {"edgeiiot"}
    assert len([d for d in wins if d not in losses]) >= 2     # CONFIRMED
    assert "**Verdict: CONFIRMED**" in open("reports/confirmatory_decision.md").read()
