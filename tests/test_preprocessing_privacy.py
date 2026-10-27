"""Public-only preprocessing must not depend on private records."""
import numpy as np
import pytest

from fedcssl.public import build_public_private, split_public_private


@pytest.mark.parametrize("dataset,frac,mode", [("toniot", 0.05, "random"), ("edgeiiot", 0.2, "srcip")])
def test_public_and_test_features_ignore_private_rows(perturbed_data_root, dataset, frac, mode):
    seed = 300
    ref = build_public_private(dataset, seed, public_frac=frac, mode=mode, preprocess="public")
    root = perturbed_data_root(dataset)
    y = np.load(root / "y_train.npy")
    _, priv = split_public_private(dataset, y, np.random.default_rng(seed), frac, mode)
    Xraw = np.load(root / "Xraw_train.npy")
    rng = np.random.default_rng(1)
    Xraw[priv] = rng.normal(scale=1e3, size=Xraw[priv].shape)       # arbitrary private values
    Xraw[priv[::7], 0] = np.nan                                       # and private missing values
    np.save(root / "Xraw_train.npy", Xraw)
    new = build_public_private(dataset, seed, public_frac=frac, mode=mode, preprocess="public")
    np.testing.assert_array_equal(ref[1][0], new[1][0])    # public features
    np.testing.assert_array_equal(ref[2][0], new[2][0])    # test features
    assert not np.array_equal(ref[0][0]["X_l"], new[0][0]["X_l"])  # private rows did change


def test_public_mode_keeps_split_and_clients():
    a = build_public_private("botiot", 301, public_frac=0.2, mode="srcip", preprocess="legacy")
    b = build_public_private("botiot", 301, public_frac=0.2, mode="srcip", preprocess="public")
    np.testing.assert_array_equal(a[1][1], b[1][1])
    for ca, cb in zip(a[0], b[0]):
        np.testing.assert_array_equal(ca["y_l"], cb["y_l"])
