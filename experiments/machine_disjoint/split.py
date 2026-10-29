"""Fully source-IP-disjoint public / private / test partitions (protocol v1,
experiments/machine_disjoint/PREDECLARED_MACHINE_DISJOINT.md).

The cleaned benchmark (data_clean/<ds>: deduplicated and class-balanced, train and test pooled) is the fixed
input; the original random train/test split is not used. Groups are source IPv4 addresses; records with an IPv6,
unspecified or non-IP source are excluded (attributable()). Assignment rule:

  majors  = groups with >= 1000 attack rows, sorted by IP string; outer split k puts majors[k] in the test set.
  toniot: public = every non-major group that contains at least one attack row (fixed across splits);
          private = the other majors.
  botiot: public = majors[(k + 1) % 4]; private = the other two majors.
  The remaining groups (benign-only, or minor attack rows in Bot-IoT) are shuffled with
  default_rng(SPLIT_SEED + k) and assigned greedily: to the test set until it holds >= TEST_BENIGN_FRAC of these
  groups' benign rows, then (Bot-IoT only) to the public pool until it holds >= PUBLIC_BENIGN_FRAC, rest private.

Group selection uses per-group class counts (label-aware benchmark construction, outside the privacy guarantee)
and no model output. Each outer split is generated once; splits are never regenerated after training.

    python experiments/machine_disjoint/split.py      # writes experiments/machine_disjoint/split_manifest.json
"""
import hashlib
import ipaddress
import json
import os

import numpy as np

PROTOCOL = "machine-disjoint-v1"
DATASETS = ["toniot", "botiot"]
SPLIT_SEED = 20261029
TEST_BENIGN_FRAC = 0.25
PUBLIC_BENIGN_FRAC = 0.10
MAJOR_MIN_ATTACK = 1000
# Columns removed from the model input before any fitting (fixed rule, independent of the data values):
# Bot-IoT "subcategory " (trailing space in the raw header) is the attack subcategory, i.e. a copy of the label.
EXCLUDED_COLUMNS = {"botiot": ["subcategory "], "toniot": []}
DATA_ROOT = os.environ.get("CLEAN_OUT", "data_clean")
MANIFEST = "experiments/machine_disjoint/split_manifest.json"


def attributable(addr):
    """True for a specified IPv4 source address. IPv6 sources are excluded because flow records cannot link a
    host's IPv6 and IPv4 addresses (the same machine could otherwise fall into two partitions); unspecified
    (0.0.0.0) and non-IP sources (MAC addresses, "0") cannot be attributed to a machine at all."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return ip.version == 4 and not ip.is_unspecified


def load_pooled(ds, return_excluded=False):
    """Cleaned benchmark, train and test pooled, restricted to records with an attributable IPv4 source."""
    d = os.path.join(DATA_ROOT, ds)
    cat = lambda k: np.concatenate([np.load(f"{d}/{k}_train.npy"), np.load(f"{d}/{k}_test.npy")])
    Xraw, y, g = cat("Xraw"), cat("y"), cat("g")
    cols = json.load(open(f"{d}/raw_columns.json"))
    ok = np.array([attributable(a) for a in g])
    if return_excluded:
        return {"rows": int((~ok).sum()), "benign": int(((~ok) & (y == 0)).sum()), "attack": int(((~ok) & (y == 1)).sum()),
                "groups": int(len(np.unique(g[~ok])))}
    return Xraw[ok], y[ok], g[ok], cols


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_counts(g, y):
    ips, inv = np.unique(g, return_inverse=True)
    return {ip: (int(b), int(a)) for ip, b, a in
            zip(ips, np.bincount(inv[y == 0], minlength=len(ips)), np.bincount(inv[y == 1], minlength=len(ips)))}


def assign(ds, k, counts):
    majors = sorted(ip for ip, (_, a) in counts.items() if a >= MAJOR_MIN_ATTACK)
    if ds == "toniot":
        public = sorted(ip for ip, (_, a) in counts.items() if a > 0 and ip not in majors)
        private = [m for i, m in enumerate(majors) if i != k]
        fill_public = False
    elif ds == "botiot":
        public = [majors[(k + 1) % len(majors)]]
        private = [m for i, m in enumerate(majors) if i not in (k, (k + 1) % len(majors))]
        fill_public = True
    else:
        raise ValueError(ds)
    test = [majors[k]]
    rest = sorted(ip for ip in counts if ip not in set(majors) | set(public))
    rest = list(np.random.default_rng(SPLIT_SEED + k).permutation(rest))
    total_b = sum(counts[ip][0] for ip in rest)
    tb = pb = 0
    for ip in rest:
        b = counts[ip][0]
        if tb < TEST_BENIGN_FRAC * total_b:
            test.append(ip); tb += b
        elif fill_public and pb < PUBLIC_BENIGN_FRAC * total_b:
            public.append(ip); pb += b
        else:
            private.append(ip)
    return {"test_major": majors[k], "majors": majors,
            "public": sorted(public), "private": sorted(private), "test": sorted(test)}


def n_splits(ds, counts):
    return sum(a >= MAJOR_MIN_ATTACK for _, a in counts.values())


def partition_indices(g, split):
    """Row indices of each partition; groups not listed (none, by construction) would be dropped."""
    return {p: np.where(np.isin(g, split[p]))[0] for p in ("public", "private", "test")}


def describe(y, idx):
    return {"rows": int(len(idx)), "benign": int((y[idx] == 0).sum()), "attack": int((y[idx] == 1).sum()),
            "attack_frac": float(y[idx].mean()) if len(idx) else None}


def build_manifest():
    out = {"protocol": PROTOCOL, "split_seed": SPLIT_SEED, "test_benign_frac": TEST_BENIGN_FRAC,
           "public_benign_frac": PUBLIC_BENIGN_FRAC, "major_min_attack": MAJOR_MIN_ATTACK,
           "group_identifier": "source IPv4 address (raw column: toniot src_ip, botiot saddr), never a model input; records with IPv6, unspecified or non-IP sources excluded",
           "excluded_columns": EXCLUDED_COLUMNS, "datasets": {}}
    for ds in DATASETS:
        Xraw, y, g, cols = load_pooled(ds)
        counts = group_counts(g, y)
        files = {k: file_sha256(os.path.join(DATA_ROOT, ds, f"{k}.npy"))
                 for k in ("Xraw_train", "Xraw_test", "y_train", "y_test", "g_train", "g_test")}
        splits = []
        for k in range(n_splits(ds, counts)):
            s = assign(ds, k, counts)
            idx = partition_indices(g, s)
            s.update(k=k, counts={p: describe(y, i) for p, i in idx.items()},
                     share_of_rows={p: len(i) / len(y) for p, i in idx.items()},
                     unassigned_rows=int(len(y) - sum(len(i) for i in idx.values())))
            splits.append(s)
        out["datasets"][ds] = {"rows": int(len(y)), "groups": len(counts), "input_files_sha256": files,
                               "excluded_non_ipv4": load_pooled(ds, return_excluded=True),
                               "raw_columns": cols, "group_class_counts": counts, "splits": splits}
    return out


if __name__ == "__main__":
    m = build_manifest()
    with open(MANIFEST, "w") as f:
        json.dump(m, f, indent=1)
    for ds, d in m["datasets"].items():
        for s in d["splits"]:
            c = s["counts"]
            print(ds, s["k"], "test major", s["test_major"], "| groups pub/priv/test",
                  len(s["public"]), len(s["private"]), len(s["test"]),
                  "| rows", {p: (c[p]["benign"], c[p]["attack"]) for p in c},
                  "| shares", {p: round(v, 3) for p, v in s["share_of_rows"].items()}, "| unassigned", s["unassigned_rows"])
