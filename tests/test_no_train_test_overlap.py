"""No test record is an exact copy of a training record (final features and pre-imputation features)."""
import numpy as np
import pytest

DATASETS = ["edgeiiot", "toniot", "botiot"]


@pytest.mark.parametrize("ds", DATASETS)
def test_final_features_disjoint(ds):
    Xtr, Xte = np.load(f"data_clean/{ds}/X_train.npy"), np.load(f"data_clean/{ds}/X_test.npy")
    train = {r.tobytes() for r in Xtr}
    assert not any(r.tobytes() in train for r in Xte)


@pytest.mark.parametrize("ds", DATASETS)
def test_raw_features_disjoint(ds):
    fill = lambda a: np.where(np.isnan(a), -9.87654321e300, a)
    Xtr, Xte = fill(np.load(f"data_clean/{ds}/Xraw_train.npy")), fill(np.load(f"data_clean/{ds}/Xraw_test.npy"))
    train = {r.tobytes() for r in Xtr}
    assert not any(r.tobytes() in train for r in Xte)


@pytest.mark.parametrize("ds", DATASETS)
def test_alignment(ds):
    assert len(np.load(f"data_clean/{ds}/Xraw_train.npy")) == len(np.load(f"data_clean/{ds}/X_train.npy"))
    assert len(np.load(f"data_clean/{ds}/Xraw_test.npy")) == len(np.load(f"data_clean/{ds}/X_test.npy"))
