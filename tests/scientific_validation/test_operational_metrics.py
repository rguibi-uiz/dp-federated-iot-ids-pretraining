"""Operational metrics (Table 10): formulas, prevalence construction, ROC operating points, aggregation.
Establishes that the reported numbers follow from the saved decisions and scores; does not establish that the
fixed threshold is a good operating point."""
import csv
import json

import numpy as np
import pytest

RAW = "reports/final_audit/table10_raw_confusion_matrices.csv"
REC = "reports/final_audit/table10_metric_reconciliation.csv"


def rows(path):
    return list(csv.DictReader(open(path)))


def f(r, k):
    return float(r[k])


def test_operational_precision_f1_fpr_from_confusion():
    for r in rows(RAW):
        tp, fp, tn, fn = (int(r[k]) for k in ("tp", "fp", "tn", "fn"))
        assert f(r, "tpr") == pytest.approx(tp / (tp + fn))
        assert f(r, "fpr") == pytest.approx(fp / (fp + tn))
        assert f(r, "precision") == pytest.approx(tp / (tp + fp) if tp + fp else 0.0)
        assert f(r, "f1") == pytest.approx(2 * tp / (2 * tp + fp + fn))


def test_confusion_matches_stored_run_and_saved_decisions():
    for r in rows(RAW)[::7]:
        root, setting = ("outputs_public_confirm_v2", r["setting"]) if "rand" in r["setting"] else \
            ("outputs_public_srcip_v2", r["setting"])
        st = json.load(open(f"{root}/{setting}/{r['method']}/seed_{r['seed']}.json"))
        assert all(int(r[k]) == st[k] for k in ("tp", "fp", "tn", "fn"))
        pred = np.load(f"results/table10_rerun/{root}/{setting}/{r['method']}/seed_{r['seed']}_pred.npy")
        assert int(pred.sum()) == st["tp"] + st["fp"]


def test_prevalence_subsampling():
    """1% prevalence: all benign kept, round(0.01/0.99 * n_benign) attacks; actual share within 1% +/- 0.02 pp."""
    for r in rows(RAW):
        n_ben = int(r["tn"]) + int(r["fp"])
        n_att = int(round(0.01 / 0.99 * n_ben))
        assert f(r, "prevalence") == pytest.approx(n_att / (n_att + n_ben))
        assert abs(f(r, "prevalence") - 0.01) < 2e-4


def test_roc_operating_points_are_achievable():
    for r in rows(RAW):
        assert f(r, "tpr1_achieved") == pytest.approx(f(r, "tpr_at_fpr1"), abs=1e-12)
        assert f(r, "fpr_at_tpr1_threshold") <= 0.01 + 1e-12


def test_aggregation_reconciliation():
    """Reported precision at 1% = mean over seeds; it differs from the pooled value only through seed heterogeneity."""
    pi = 0.01
    for r in rows(REC):
        a = pi * f(r, "mean_tpr") / (pi * f(r, "mean_tpr") + (1 - pi) * f(r, "mean_fpr"))
        assert f(r, "A_precision_from_mean_rates") == pytest.approx(a)
        assert f(r, "D_pooled_confusion") == pytest.approx(a, abs=1e-9)  # equal test sizes per seed
        assert abs(f(r, "C_mean_monte_carlo") - f(r, "B_mean_per_seed_analytic")) < 0.005
        if r["setting"].startswith("botiot"):
            # Correction v1: the earlier reported Bot-IoT values were computed with the leaked label column.
            assert f(r, "new_minus_reported") < -0.3
        else:
            assert abs(f(r, "new_minus_reported")) < 0.002
