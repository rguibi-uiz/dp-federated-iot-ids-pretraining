"""Public pretraining sees only the public pool; the released model is the fixed final round."""
import numpy as np
import torch

from fedcssl.public import build_public_private, pretrain_public, split_public_private
from fedcssl.train import HP, run_federated
from tests.conftest import tiny_clients


def test_public_pretraining_independent_of_private_rows(perturbed_data_root):
    dataset, seed, frac = "toniot", 202, 0.05
    _, public, _ = build_public_private(dataset, seed, public_frac=frac, preprocess="public")
    ref = pretrain_public(public, "sup", seed, epochs=1)
    root = perturbed_data_root(dataset)
    y = np.load(root / "y_train.npy")
    _, priv = split_public_private(dataset, y, np.random.default_rng(seed), frac, "random")
    Xraw = np.load(root / "Xraw_train.npy")
    Xraw[priv] = 12345.0
    np.save(root / "Xraw_train.npy", Xraw)
    _, public2, _ = build_public_private(dataset, seed, public_frac=frac, preprocess="public")
    new = pretrain_public(public2, "sup", seed, epochs=1)
    for k in ref:
        assert torch.equal(ref[k], new[k]), k


def test_release_is_final_round(monkeypatch):
    monkeypatch.setitem(HP, "rounds", 3)
    clients, test = tiny_clients()
    out = run_federated("fedavg_dp", clients, test, seed=0, sigma=1.0)
    assert out["released_round"] == 3 and len(out["history"]) == 3
