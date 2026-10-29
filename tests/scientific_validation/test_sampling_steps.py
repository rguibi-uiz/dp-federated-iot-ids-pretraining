"""Sampling-rate and step-count invariants, in the historical mode (used for every reported experiment) and in the
exact-integer mode. These are implementation checks; the privacy statement itself rests on the cited analysis."""
import math

import numpy as np
import pytest
import torch
from opacus.accountants import RDPAccountant

from fedcssl.train import HP, batches_per_epoch, sampling_rate, supervised
from src.model import FedCSSLModel

EDGE_SIZES = [1, 2, 63, 64, 65, 127, 128, 129, 6700, 6720, 6721]


def data(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    return X, (X[:, 0] > 0).astype(np.int64)


def local(m, n=None, seed=0, sigma=1.0):
    X, y = data(m if n is None else n, seed)
    torch.manual_seed(seed)
    acc = RDPAccountant()
    steps = supervised(FedCSSLModel(4, 16, 8, 4, 2), X, y, dp={"sigma": sigma}, accountants=(acc,), public_size=m)
    return steps, acc


@pytest.mark.parametrize("m", EDGE_SIZES)
def test_integer_batch_count(m):
    assert batches_per_epoch(m) == math.ceil(m / HP["batch_size"]) == -(-m // 64)
    assert sampling_rate(m) == 1.0 / batches_per_epoch(m)


@pytest.mark.parametrize("m", [1, 63, 64, 65, 128, 129, 6700])
def test_historical_mode_runs_int_one_over_q_steps(m):
    """Historical mode: steps per epoch = int(1/q) as executed by Opacus (6700 is a truncated case: 104, not 105)."""
    steps, acc = local(m)
    assert steps == int(1 / sampling_rate(m))
    assert sum(h[2] for h in acc.history) == steps          # accountant counts every executed step
    if m == 6700:
        assert steps == batches_per_epoch(m) - 1


@pytest.mark.parametrize("m", [1, 63, 64, 65, 128, 129, 6700])
def test_exact_mode_runs_ceil_steps(monkeypatch, m):
    monkeypatch.setitem(HP, "exact_steps", True)
    steps, acc = local(m)
    assert steps == batches_per_epoch(m)
    assert sum(h[2] for h in acc.history) == steps


def test_empty_batches_are_accounted_steps():
    """2 records, public size 640 (q = 0.1): most batches are empty, yet each is a noised and accounted step."""
    steps, acc = local(640, n=2)
    assert steps == 10 and sum(h[2] for h in acc.history) == 10


def test_parameters_independent_of_record_values():
    """Same public size, different record values and counts: identical step count and accounted budget."""
    s1, a1 = local(1000, n=1000, seed=1)
    s2, a2 = local(1000, n=999, seed=2)
    assert s1 == s2
    assert a1.get_epsilon(1e-5) == a2.get_epsilon(1e-5)
