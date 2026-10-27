import os
import shutil
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


@pytest.fixture
def perturbed_data_root(tmp_path, monkeypatch):
    """Copy of data_clean/ in which the caller can overwrite private rows; DATA_ROOT points to it."""
    import fedcssl.data
    import fedcssl.public

    def make(dataset):
        dst = tmp_path / "data_clean" / dataset
        shutil.copytree(os.path.join(ROOT, "data_clean", dataset), dst)
        monkeypatch.setattr(fedcssl.data, "DATA_ROOT", str(tmp_path / "data_clean"))
        monkeypatch.setattr(fedcssl.public, "DATA_ROOT", str(tmp_path / "data_clean"))
        return dst
    return make


def tiny_clients(n_sizes=(70, 150, 300), d=6, seed=0):
    """Small synthetic federation for fast DP-mechanics tests."""
    rng = np.random.default_rng(seed)
    clients = []
    for n in n_sizes:
        X = rng.normal(size=(n, d)).astype(np.float32)
        y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(np.int64)
        clients.append({"X_l": X, "y_l": y, "X_u": X[:0]})
    Xt = rng.normal(size=(200, d)).astype(np.float32)
    return clients, (Xt, (Xt[:, 0] > 0).astype(np.int64))
