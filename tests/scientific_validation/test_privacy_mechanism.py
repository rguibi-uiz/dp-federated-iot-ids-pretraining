"""Privacy-mechanism invariants. These establish that the implementation matches the mechanism analyzed in
Proposition 1 (fixed q, steps and scaling from the public size; noise in every step); they do not by
themselves prove differential privacy, which rests on the cited analysis of the subsampled Gaussian."""
import copy
import math

import numpy as np
import torch
from opacus import PrivacyEngine

from fedcssl.train import HP, public_size, run_federated, sampling_rate, supervised
from src.model import FedCSSLModel


def data(n, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    return X, (X[:, 0] > 0).astype(np.int64)


def run_local(X, y, m, sigma=1.0, seed=0):
    torch.manual_seed(seed)
    model = FedCSSLModel(X.shape[1], 16, 8, 4, 2)
    seen = {}
    orig = PrivacyEngine.make_private

    def spy(self, **kw):
        out = orig(self, **kw)
        seen["opt"] = out[1]
        return out
    PrivacyEngine.make_private = spy
    try:
        steps = supervised(model, X, y, dp={"sigma": sigma}, public_size=m)
    finally:
        PrivacyEngine.make_private = orig
    return steps, seen["opt"], model


def test_privacy_adjacency_assumptions():
    """Neighbouring datasets (one record added) with the same public size run identical mechanism parameters."""
    m = 1000
    X, y = data(m)
    X2, y2 = np.vstack([X, X[:1] + 1]), np.concatenate([y, y[:1]])
    s1, o1, _ = run_local(X, y, m)
    s2, o2, _ = run_local(X2, y2, m)
    assert s1 == s2 == math.ceil(m / HP["batch_size"])
    assert o1.expected_batch_size == o2.expected_batch_size == int(m / int(1 / sampling_rate(m)))
    assert o1.noise_multiplier == o2.noise_multiplier and o1.max_grad_norm == o2.max_grad_norm == HP["max_grad_norm"]


def test_empty_poisson_batches_still_add_noise():
    """With 2 records and public size 640 (q = 0.1), most batches are empty; every step must still add noise."""
    X, y = data(2)
    torch.manual_seed(1)
    model = FedCSSLModel(5, 16, 8, 4, 2)
    before = copy.deepcopy(model.classifier.fc.weight.data)
    steps = supervised(model, X, y, dp={"sigma": 1.0}, public_size=640)
    assert steps == 10
    assert not torch.equal(before, model.classifier.fc.weight.data)


def test_aggregation_and_calibration_use_public_size(monkeypatch):
    """The server-side weight and sigma calibration depend on the declared size, not on the data held."""
    monkeypatch.setitem(HP, "rounds", 2)
    rng = np.random.default_rng(0)
    clients = []
    for n in (300, 300, 300):
        X = rng.normal(size=(n, 5)).astype(np.float32)
        clients.append({"X_l": X, "y_l": (X[:, 0] > 0).astype(np.int64), "X_u": X[:0], "m": 300})
    Xt = rng.normal(size=(50, 5)).astype(np.float32)
    test = (Xt, (Xt[:, 0] > 0).astype(np.int64))
    a = run_federated("fedavg_dp", clients, test, seed=0, target_eps=3.0)
    clients[0] = dict(clients[0], X_l=clients[0]["X_l"][:-1], y_l=clients[0]["y_l"][:-1])   # remove one record
    b = run_federated("fedavg_dp", clients, test, seed=0, target_eps=3.0)
    assert a["sigma"] == b["sigma"]
    for k in a["clients"]:
        assert a["clients"][k].get("sample_rate") == b["clients"][k].get("sample_rate")
        assert a["clients"][k]["dp_steps"] == b["clients"][k]["dp_steps"]
        assert a["clients"][k].get("eps_rdp") == b["clients"][k].get("eps_rdp")
    assert public_size(clients[0]) == 300
