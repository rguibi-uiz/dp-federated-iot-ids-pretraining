"""Source-IP public pools share no source machine with the private clients."""
import numpy as np
import pytest

from fedcssl.public import split_public_private


@pytest.mark.parametrize("ds", ["edgeiiot", "toniot", "botiot"])
@pytest.mark.parametrize("seed", range(300, 310))
def test_public_private_machines_disjoint(ds, seed):
    y = np.load(f"data_clean/{ds}/y_train.npy")
    g = np.load(f"data_clean/{ds}/g_train.npy")
    pub, priv = split_public_private(ds, y, np.random.default_rng(seed), 0.2, "srcip")
    assert len(np.intersect1d(pub, priv)) == 0 and len(pub) + len(priv) == len(y)
    assert set(g[pub]).isdisjoint(set(g[priv]))
