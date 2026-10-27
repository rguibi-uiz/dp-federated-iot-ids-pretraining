"""Source-IP public pools share no source machine with the private clients, and the fast pool search
selects exactly the same pool as the original row-wise search."""
import numpy as np
import pytest

from fedcssl.public import split_public_private, srcip_public


def srcip_public_rowwise(groups, y, rng, target=0.2, band=(0.1, 0.3), tries=5000):
    """Original implementation (used for every stored source-IP run)."""
    ips = np.unique(groups)
    best, best_gap = None, np.inf
    for _ in range(tries):
        chosen = rng.choice(ips, rng.integers(1, len(ips)), replace=False)
        mask = np.isin(groups, chosen)
        shares = [mask[y == c].mean() for c in (0, 1)]
        if not all(band[0] <= s <= band[1] for s in shares):
            continue
        gap = abs(mask.mean() - target)
        if gap < best_gap:
            best, best_gap = mask, gap
    return np.where(best)[0], np.where(~best)[0]


@pytest.mark.parametrize("ds", ["edgeiiot", "toniot", "botiot"])
@pytest.mark.parametrize("seed", range(300, 310))
def test_public_private_machines_disjoint(ds, seed):
    y = np.load(f"data_clean/{ds}/y_train.npy")
    g = np.load(f"data_clean/{ds}/g_train.npy")
    pub, priv = split_public_private(ds, y, np.random.default_rng(seed), 0.2, "srcip")
    assert len(np.intersect1d(pub, priv)) == 0 and len(pub) + len(priv) == len(y)
    assert set(g[pub]).isdisjoint(set(g[priv]))


@pytest.mark.parametrize("ds,seed", [("edgeiiot", 300), ("toniot", 205), ("botiot", 309)])
def test_fast_search_matches_original(ds, seed):
    y = np.load(f"data_clean/{ds}/y_train.npy")
    g = np.load(f"data_clean/{ds}/g_train.npy")
    a = srcip_public(g, y, np.random.default_rng(seed))
    b = srcip_public_rowwise(g, y, np.random.default_rng(seed))
    np.testing.assert_array_equal(a[0], b[0])
