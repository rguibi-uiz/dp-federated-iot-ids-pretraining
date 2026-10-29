"""Machine-disjoint protocol v1: split integrity, preprocessing isolation and DP configuration."""
import glob
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments", "machine_disjoint"))
import split as S  # noqa: E402

MAN = json.load(open(os.path.join(ROOT, S.MANIFEST)))
CASES = [(ds, s["k"]) for ds, d in MAN["datasets"].items() for s in d["splits"]]
IDENTIFIERS = {"src_ip", "dst_ip", "src_port", "dst_port", "saddr", "daddr", "sport", "dport", "ts", "stime",
               "ltime", "pkSeqID", "flow_id", "smac", "dmac", "ip.src_host", "ip.dst_host"}


def _split(ds, k):
    return MAN["datasets"][ds]["splits"][k]


def test_manifest_is_deterministic():
    assert json.loads(json.dumps(S.build_manifest())) == MAN   # JSON round trip: tuples become lists


@pytest.mark.parametrize("ds", MAN["datasets"])
def test_input_hashes_match(ds):
    for k, h in MAN["datasets"][ds]["input_files_sha256"].items():
        assert S.file_sha256(os.path.join(S.DATA_ROOT, ds, f"{k}.npy")) == h


@pytest.mark.parametrize("ds,k", CASES)
def test_three_way_disjoint_and_complete(ds, k):
    s = _split(ds, k)
    pub, priv, test = set(s["public"]), set(s["private"]), set(s["test"])
    assert not pub & priv and not pub & test and not priv & test
    assert pub | priv | test == set(MAN["datasets"][ds]["group_class_counts"])
    _, y, g, _ = S.load_pooled(ds)
    idx = S.partition_indices(g, s)
    sets = {p: set(np.unique(g[i])) for p, i in idx.items()}
    assert not sets["public"] & sets["test"] and not sets["private"] & sets["test"] and not sets["public"] & sets["private"]
    assert sum(len(i) for i in idx.values()) == len(y)


@pytest.mark.parametrize("ds,k", CASES)
def test_class_coverage(ds, k):
    for p in ("public", "private", "test"):
        c = _split(ds, k)["counts"][p]
        assert c["benign"] >= 100 and c["attack"] >= 100, (p, c)


def test_each_major_attacker_is_tested_once():
    for ds, d in MAN["datasets"].items():
        majors = d["splits"][0]["majors"]
        assert sorted(s["test_major"] for s in d["splits"]) == majors


@pytest.mark.parametrize("ds,k", CASES)
def test_no_identifier_or_label_columns_in_features(ds, k):
    sys.path.insert(0, ROOT)
    from run import build
    clients, public, test, features = build(ds, k, 500)
    assert not IDENTIFIERS & set(features)
    assert not set(S.EXCLUDED_COLUMNS[ds]) & set(features)
    assert "subcategory " not in features and "category" not in features and "type" not in features
    # preprocessing fitted on public rows only: public features are standardized exactly
    X = public[0]
    assert np.allclose(X.mean(0), 0, atol=1e-4) and np.allclose(X.std(0), 1, atol=1e-3)
    assert sum(c["m"] for c in clients) == _split(ds, k)["counts"]["private"]["rows"]
    assert len(test[1]) == _split(ds, k)["counts"]["test"]["rows"]


def test_preprocessing_ignores_private_and_test_rows():
    sys.path.insert(0, ROOT)
    from fedcssl.public import fit_public_preprocessing
    Xraw, y, g, cols = S.load_pooled("toniot")
    idx = S.partition_indices(g, _split("toniot", 0))
    z1, keep1 = fit_public_preprocessing(Xraw[idx["public"]])
    probe = Xraw[idx["test"][:50]]
    Xmod = Xraw.copy()
    Xmod[idx["test"]] = 1e6
    Xmod[idx["private"]] = -1e6
    z2, keep2 = fit_public_preprocessing(Xmod[idx["public"]])
    assert (keep1 == keep2).all() and np.array_equal(z1(probe), z2(probe))


RESULTS = sorted(glob.glob(os.path.join(ROOT, "results/machine_disjoint/runs/*/split*/*_eps*/seed_*.json")))


@pytest.mark.skipif(not RESULTS, reason="no machine-disjoint DP runs yet")
@pytest.mark.parametrize("path", RESULTS)
def test_dp_runs_exact_steps_and_budget(path):
    r = json.load(open(path))
    assert r["exact_steps"] is True and r["released_round"] == r["rounds"] == 30
    assert r["epsilon_worst"] <= r["target"] + 1e-9 and r["epsilon_worst_prv"] <= r["epsilon_worst"]
    for c in r["clients"].values():
        assert c["public_size"] == c["n_labeled"]
        if c["rounds_selected"]:
            steps = math.ceil(c["public_size"] / 64)
            assert c["dp_steps"] == c["rounds_selected"] * steps
            assert abs(c["sample_rate"] - 1 / steps) < 1e-15
