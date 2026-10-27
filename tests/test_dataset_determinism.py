"""Dataset hashes match the manifest; partitions are deterministic in the seed."""
import json

import numpy as np

from fedcssl.data import build_clients
from fedcssl.public import build_public_private
from scripts.build_manifest import dataset_hashes


def test_hashes_match_manifest():
    assert dataset_hashes() == json.load(open("manifests/manifest_meta.json"))["dataset_hashes"]


def test_partitions_deterministic():
    a, _, _ = build_clients("toniot", 3, label_frac=0.2)
    b, _, _ = build_clients("toniot", 3, label_frac=0.2)
    for ca, cb in zip(a, b):
        np.testing.assert_array_equal(ca["X_l"], cb["X_l"])
        np.testing.assert_array_equal(ca["X_u"], cb["X_u"])
    p1 = build_public_private("edgeiiot", 305, mode="srcip", preprocess="public")
    p2 = build_public_private("edgeiiot", 305, mode="srcip", preprocess="public")
    np.testing.assert_array_equal(p1[1][0], p2[1][0])
