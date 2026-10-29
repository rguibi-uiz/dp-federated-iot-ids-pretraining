"""DP-SGD configuration, step accounting, accountant persistence and calibration."""
import glob
import json
import math

import numpy as np
import pytest
from opacus import PrivacyEngine
from opacus.accountants import PRVAccountant, RDPAccountant

from fedcssl.train import HP, run_federated
from tests.conftest import tiny_clients


def fresh_eps(sigma, q, steps, delta, cls=RDPAccountant):
    acc = cls()
    acc.history = [(sigma, q, steps)]
    return acc.get_epsilon(delta)


def test_make_private_configuration(monkeypatch):
    monkeypatch.setitem(HP, "rounds", 2)
    seen = []
    orig = PrivacyEngine.make_private

    def spy(self, **kw):
        seen.append(kw)
        return orig(self, **kw)
    monkeypatch.setattr(PrivacyEngine, "make_private", spy)
    clients, test = tiny_clients()
    run_federated("fedavg_dp", clients, test, seed=0, sigma=1.7)
    assert seen and all(k["noise_multiplier"] == 1.7 and k["max_grad_norm"] == HP["max_grad_norm"] for k in seen)
    # Poisson sampling is done by fedcssl's own DPDataLoader with q = 1/ceil(m/B) from the public size, so Opacus'
    # make_private is called with poisson_sampling=False (its loader is discarded).
    assert all(k.get("poisson_sampling") is False for k in seen)


def test_poisson_sampler_uses_public_size(monkeypatch):
    import fedcssl.train as tr
    rates = []
    orig = tr.DPDataLoader

    def spy(dataset, **kw):
        rates.append((len(dataset), kw["sample_rate"]))
        return orig(dataset, **kw)
    monkeypatch.setattr(tr, "DPDataLoader", spy)
    monkeypatch.setitem(HP, "rounds", 2)
    clients, test = tiny_clients()
    run_federated("fedavg_dp", clients, test, seed=0, sigma=1.0)
    assert rates and all(q == pytest.approx(1 / math.ceil(n / HP["batch_size"])) for n, q in rates)


def test_steps_counted_and_accountants_persist(monkeypatch):
    monkeypatch.setitem(HP, "rounds", 4)
    clients, test = tiny_clients()
    out = run_federated("fedavg_dp", clients, test, seed=1, sigma=1.0)
    for k, c in out["clients"].items():
        batches = math.ceil(c["n_labeled"] / HP["batch_size"])
        assert c["dp_steps"] == c["rounds_selected"] * HP["local_epochs"] * batches
        if c["dp_steps"]:
            assert c["sample_rate"] == pytest.approx(1 / batches)
            assert c["eps_rdp"] == pytest.approx(fresh_eps(1.0, 1 / batches, c["dp_steps"], HP["delta"]), rel=1e-9)
            assert np.isfinite(c["eps_rdp"]) and np.isfinite(c["eps_prv"]) and c["eps_prv"] <= c["eps_rdp"] + 1e-6


@pytest.mark.parametrize("target", [3.0, 8.0])
def test_calibration_meets_target(monkeypatch, target):
    monkeypatch.setitem(HP, "rounds", 5)
    clients, test = tiny_clients(seed=2)
    out = run_federated("fedavg_dp", clients, test, seed=2, target_eps=target)
    assert out["epsilon_worst"] <= target + 1e-9
    assert out["epsilon_worst"] >= target - 0.05


@pytest.mark.parametrize("root", ["outputs_public_confirm", "outputs_public_srcip"])
def test_stored_budgets_recompute(root):
    files = sorted(glob.glob(f"{root}/**/pub_sup_eps3/seed_*.json", recursive=True))[:6]
    assert files
    for f in files:
        r = json.load(open(f))
        for c in r["clients"].values():
            if c["dp_steps"]:
                assert c["eps_rdp"] == pytest.approx(
                    fresh_eps(r["sigma"], c["sample_rate"], c["dp_steps"], r["delta"]), rel=1e-9)
        assert r["epsilon_worst"] == pytest.approx(3.0, abs=1e-6)
