"""Regression tests for target leakage (correction v1, Bot-IoT `subcategory `): no target-derived column, in any
spelling, may reach the model features of any dataset, and no single feature may determine the label."""
import json
import os

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from data_prep.prepare_clean import TARGET_COLUMNS, assert_no_target_columns, normalize, strip_columns

DATASETS = ["botiot", "toniot", "edgeiiot"]


@pytest.mark.parametrize("variant", ["subcategory ", " subcategory", "Subcategory", "SUBCATEGORY\t", "category ",
                                     " attack", "Attack "])
def test_guard_catches_whitespace_and_case_variants(variant):
    with pytest.raises(ValueError):
        assert_no_target_columns("botiot", ["pkts", variant])


def test_guard_other_datasets():
    for name, bad in (("toniot", " type"), ("toniot", "Label "), ("edgeiiot", "attack_type "), ("edgeiiot", " Attack_label")):
        with pytest.raises(ValueError):
            assert_no_target_columns(name, ["x", bad])
    assert_no_target_columns("toniot", ["proto", "dns_rejected"])   # legitimate names pass


def test_strip_columns_removes_padded_target_column():
    import pandas as pd
    from data_prep.prepare_clean import CONFIGS
    df = pd.DataFrame({"saddr": ["1.1.1.1"], "pkts": [3], "attack": [1], "category": ["DoS"], "subcategory ": ["TCP"]})
    out = strip_columns(df, CONFIGS["botiot"])
    assert set(out.columns) == {"_group", "pkts", "label"}


@pytest.mark.parametrize("ds", DATASETS)
def test_no_target_column_in_cleaned_features(ds):
    cols = json.load(open(f"data_clean/{ds}/raw_columns.json"))
    assert not {normalize(c) for c in cols} & {normalize(c) for c in TARGET_COLUMNS[ds]}
    rep = json.load(open(f"reports/data_cleaning_{ds}.json"))
    assert not {normalize(c) for c in rep["features"]} & {normalize(c) for c in TARGET_COLUMNS[ds]}


@pytest.mark.parametrize("ds", DATASETS)
def test_no_single_feature_determines_the_label(ds):
    X, y = np.load(f"data_clean/{ds}/X_train.npy"), np.load(f"data_clean/{ds}/y_train.npy")
    for j in range(X.shape[1]):
        a = roc_auc_score(y, X[:, j])
        assert max(a, 1 - a) < 0.99, (ds, j, a)
