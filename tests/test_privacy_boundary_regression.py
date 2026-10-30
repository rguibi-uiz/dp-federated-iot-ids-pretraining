"""Test E (correction v2): privacy boundary of the self-supervised training path.
Labeled records may only reach the model through the DP-SGD step; unlabeled pools only through the unsupervised step;
step accounting must match Proposition 1. Diagnostic regression checks, not a proof."""
import numpy as np
import pytest
from opacus.accountants import RDPAccountant

import fedcssl.train as T


def ssl_clients(sizes=(90, 160, 240), d=6, seed=0):
    rng = np.random.default_rng(seed)
    clients = []
    for n in sizes:
        X = rng.normal(size=(n, d)).astype(np.float32)
        y = (X[:, 0] > 0).astype(np.int64)
        clients.append({"X_l": X, "y_l": y, "X_u": rng.normal(size=(2 * n, d)).astype(np.float32), "m": n})
    Xt = rng.normal(size=(100, d)).astype(np.float32)
    return clients, (Xt, (Xt[:, 0] > 0).astype(np.int64))


@pytest.mark.parametrize("method", ["fed_cssl_dp", "fed_mfr_dp"])
def test_labeled_data_only_through_dp_and_unlabeled_only_through_ssl(monkeypatch, method):
    clients, test = ssl_clients()
    seen = {"sup": [], "ssl": []}
    sup, pre = T.supervised, (T.mfr_pretrain if method == "fed_mfr_dp" else T.cssl_pretrain)

    def sup_spy(model, X, y, **kw):
        seen["sup"].append((id(X), kw.get("dp") is not None))
        return sup(model, X, y, **kw)

    def pre_spy(model, X_u):
        seen["ssl"].append(id(X_u))
        return pre(model, X_u)
    monkeypatch.setattr(T, "supervised", sup_spy)
    monkeypatch.setattr(T, "mfr_pretrain" if method == "fed_mfr_dp" else "cssl_pretrain", pre_spy)
    monkeypatch.setitem(T.HP, "rounds", 2)
    T.run_federated(method, clients, test, seed=0, sigma=1.0)
    labeled, unlabeled = {id(c["X_l"]) for c in clients}, {id(c["X_u"]) for c in clients}
    assert seen["sup"] and all(x in labeled and dp for x, dp in seen["sup"])   # labeled data: DP step only
    assert seen["ssl"] and set(seen["ssl"]) <= unlabeled                       # SSL step: unlabeled pools only


@pytest.mark.parametrize("exact", [False, True])
def test_ssl_step_accounting_matches_proposition(monkeypatch, exact):
    clients, test = ssl_clients()
    monkeypatch.setitem(T.HP, "rounds", 3)
    monkeypatch.setitem(T.HP, "exact_steps", exact)
    r = T.run_federated("fed_cssl_dp", clients, test, seed=1, sigma=1.2)
    for k, c in r["clients"].items():
        if not c["rounds_selected"]:
            continue
        b = T.batches_per_epoch(c["public_size"])
        per_epoch = b if exact else int(1 / (1.0 / b))
        assert c["dp_steps"] == c["rounds_selected"] * T.HP["local_epochs"] * per_epoch
        acc = RDPAccountant()
        acc.history = [(1.2, 1.0 / b, c["dp_steps"])]
        assert acc.get_epsilon(T.HP["delta"]) == pytest.approx(c["eps_rdp"], rel=1e-12)
    assert r["epsilon_worst"] == max(c["eps_rdp"] for c in r["clients"].values() if "eps_rdp" in c)


def test_server_sees_only_model_states(monkeypatch):
    """The aggregation step receives model state dicts and public weights only (the transcript of Proposition 1)."""
    clients, test = ssl_clients()
    calls = []
    avg = T.average

    def avg_spy(states, sizes):
        calls.append((states, sizes))
        return avg(states, sizes)
    monkeypatch.setattr(T, "average", avg_spy)
    monkeypatch.setitem(T.HP, "rounds", 2)
    T.run_federated("fed_cssl_dp", clients, test, seed=0, sigma=1.0)
    for states, sizes in calls:
        assert all(isinstance(s, dict) and all(hasattr(v, "shape") for v in s.values()) for s in states)
        assert set(sizes) <= {c["m"] for c in clients}
