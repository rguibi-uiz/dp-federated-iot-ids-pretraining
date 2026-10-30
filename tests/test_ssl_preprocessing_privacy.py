"""Correction v2: in the self-supervised setting the preprocessing must be a function of the unlabeled pools only,
so that the DP guarantee for the labeled pools holds conditional on the unlabeled pools (Section 3, exclusion ii).
These are diagnostic checks of the data dependence, not a proof."""
import numpy as np
import pytest

import fedcssl.public
from fedcssl.data import build_clients, split_indices


def _mutate(root, rows, rng):
    Xraw = np.load(root / "Xraw_train.npy")
    Xraw[rows] = rng.normal(scale=1e3, size=Xraw[rows].shape)
    Xraw[rows[::3], 0] = np.nan
    np.save(root / "Xraw_train.npy", Xraw)


@pytest.mark.parametrize("dataset,seed,lf", [("toniot", 100, 0.05), ("edgeiiot", 0, 0.2), ("botiot", 3, 0.1)])
def test_A_labeled_mutation_leaves_preprocessing_unchanged(perturbed_data_root, dataset, seed, lf):
    """Test A: overwrite every labeled record of every client; unlabeled and test features must not change."""
    ref, _, ref_test = build_clients(dataset, seed, label_frac=lf)
    root = perturbed_data_root(dataset)
    y = np.load(root / "y_train.npy")
    lab = np.concatenate([l for l, _ in split_indices(y, seed, label_frac=lf)])
    _mutate(root, lab, np.random.default_rng(1))
    new, _, new_test = build_clients(dataset, seed, label_frac=lf)
    for a, b in zip(ref, new):
        np.testing.assert_array_equal(a["X_u"], b["X_u"])        # same transform on unchanged rows
        assert a["m"] == b["m"] and a["X_l"].shape == b["X_l"].shape   # same columns, same declared sizes
        np.testing.assert_array_equal(a["y_l"], b["y_l"])
    np.testing.assert_array_equal(ref_test[0], new_test[0])
    assert not np.array_equal(ref[0]["X_l"], new[0]["X_l"])     # the labeled rows did change


def test_A_trainsplit_mode_documents_the_old_dependence(perturbed_data_root):
    """The pre-correction features were fitted on the whole training split: they are precomputed in data_clean/,
    whose transform used labeled rows. Refitting the same rules on all training rows shows the dependence."""
    from fedcssl.public import fit_public_preprocessing
    root = perturbed_data_root("toniot")
    Xraw = np.load(root / "Xraw_train.npy")
    y = np.load(root / "y_train.npy")
    lab = np.concatenate([l for l, _ in split_indices(y, 100, label_frac=0.05)])
    z1, _ = fit_public_preprocessing(Xraw)
    Xm = Xraw.copy()
    Xm[lab[:1]] = 1e6
    z2, _ = fit_public_preprocessing(Xm)
    probe = Xraw[np.setdiff1d(np.arange(len(y)), lab)[:20]]
    assert not np.array_equal(z1(probe), z2(probe))            # one labeled record moves the old-style transform


@pytest.mark.parametrize("dataset,seed,lf", [("toniot", 101, 0.2), ("botiot", 105, 0.05)])
def test_B_fit_only_sees_unlabeled_rows(monkeypatch, dataset, seed, lf):
    """Test B: instrument the fitting function; it must receive exactly the unlabeled rows."""
    seen = []
    orig = fedcssl.public.fit_public_preprocessing

    def spy(X):
        seen.append(X.copy())
        return orig(X)
    monkeypatch.setattr(fedcssl.public, "fit_public_preprocessing", spy)
    build_clients(dataset, seed, label_frac=lf)
    y = np.load(f"data_clean/{dataset}/y_train.npy")
    unl = np.concatenate([u for _, u in split_indices(y, seed, label_frac=lf)])
    Xraw = np.load(f"data_clean/{dataset}/Xraw_train.npy")
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], Xraw[unl])


def test_C_test_mutation_leaves_training_unchanged(perturbed_data_root):
    """Test C: changing held-out test records changes nothing used for training."""
    ref, ref_train, _ = build_clients("edgeiiot", 7, label_frac=0.2)
    root = perturbed_data_root("edgeiiot")
    Xt = np.load(root / "Xraw_test.npy")
    Xt[:] = np.random.default_rng(2).normal(scale=1e3, size=Xt.shape)
    np.save(root / "Xraw_test.npy", Xt)
    new, new_train, _ = build_clients("edgeiiot", 7, label_frac=0.2)
    np.testing.assert_array_equal(ref_train[0], new_train[0])
    for a, b in zip(ref, new):
        np.testing.assert_array_equal(a["X_l"], b["X_l"])
        np.testing.assert_array_equal(a["X_u"], b["X_u"])


def test_D_one_client_labeled_change_affects_only_that_client(perturbed_data_root):
    """Test D: changing client k's labeled records leaves every other client's data and every declared size fixed."""
    ref, _, _ = build_clients("toniot", 2, label_frac=0.1)
    root = perturbed_data_root("toniot")
    y = np.load(root / "y_train.npy")
    parts = split_indices(y, 2, label_frac=0.1)
    _mutate(root, parts[4][0], np.random.default_rng(3))
    new, _, _ = build_clients("toniot", 2, label_frac=0.1)
    for k, (a, b) in enumerate(zip(ref, new)):
        assert a["m"] == b["m"]
        np.testing.assert_array_equal(a["X_u"], b["X_u"])
        if k != 4:
            np.testing.assert_array_equal(a["X_l"], b["X_l"])
    assert not np.array_equal(ref[4]["X_l"], new[4]["X_l"])


def test_modes_share_partition():
    a, _, _ = build_clients("botiot", 9, label_frac=0.05, preprocess="trainsplit")
    b, _, _ = build_clients("botiot", 9, label_frac=0.05, preprocess="unlabeled")
    for ca, cb in zip(a, b):
        np.testing.assert_array_equal(ca["y_l"], cb["y_l"])
        assert ca["m"] == cb["m"] and len(ca["X_u"]) == len(cb["X_u"])
