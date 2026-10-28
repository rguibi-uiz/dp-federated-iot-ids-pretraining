"""Manuscript tables are exactly what the generators produce from the stored artifacts."""
import filecmp
import os
import shutil
import subprocess
import sys


def test_table_artifact_consistency(tmp_path):
    shutil.copytree("paper/tables", tmp_path / "before")
    subprocess.run([sys.executable, "paper/make_tables.py"], check=True, env={**os.environ, "PYTHONPATH": "."},
                   capture_output=True)
    cmp = filecmp.dircmp(tmp_path / "before", "paper/tables")
    assert not cmp.diff_files and not cmp.left_only and not cmp.right_only, cmp.diff_files


def test_paired_seed_alignment():
    import json
    for root, setting, seeds in (("outputs_public_confirm_v2", "edgeiiot_rand0.05", range(200, 210)),
                                 ("outputs_public_srcip_v2", "toniot", range(300, 310))):
        for k in seeds:
            a = json.load(open(f"{root}/{setting}/pub_sup_eps3/seed_{k}.json"))
            b = json.load(open(f"{root}/{setting}/scratch_eps3/seed_{k}.json"))
            assert a["seed"] == b["seed"] == k
            assert [c["n_labeled"] for c in a["clients"].values()] == [c["n_labeled"] for c in b["clients"].values()]
