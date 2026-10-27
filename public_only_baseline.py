"""Descriptive baseline (not part of the pre-declared rule): the public-pretrained model
evaluated directly, with no federated training on private clients.
Writes reports/public_only_baseline.json."""

import json
from multiprocessing import Pool

import numpy as np
import torch

from run_public_confirm import SEEDS, SETTINGS


def run(args):
    setting, seed = args
    torch.set_num_threads(1)
    from fedcssl.public import build_public_private, pretrain_public
    from fedcssl.train import evaluate
    from src.model import FedCSSLModel
    ds, frac, mode = SETTINGS[setting]
    _, public, test = build_public_private(ds, seed, public_frac=frac, mode=mode)
    model = FedCSSLModel(public[0].shape[1], 128, 64, 32, 2)
    model.load_state_dict(pretrain_public(public, "sup", seed))
    m = evaluate(model, *test)
    return setting, seed, m["auc"], m["f1"]


if __name__ == "__main__":
    with Pool(16) as pool:
        rows = pool.map(run, [(s, seed) for s in SETTINGS for seed in SEEDS])
    out = {}
    for s in SETTINGS:
        auc = [r[2] for r in rows if r[0] == s]
        f1 = [r[3] for r in rows if r[0] == s]
        out[s] = {"auc": float(np.mean(auc)), "auc_sd": float(np.std(auc, ddof=1)), "f1": float(np.mean(f1))}
        print(f"{s}: public-only AUC {out[s]['auc']:.4f} ± {out[s]['auc_sd']:.4f}, F1 {out[s]['f1']:.4f}")
    json.dump(out, open("reports/public_only_baseline.json", "w"), indent=1)
