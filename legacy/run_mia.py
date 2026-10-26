"""
Membership Inference Attack (MIA) on the shared contrastive encoder.

Motivated by Reviewer 2: Stage-1 contrastive pretraining runs on raw client
data with NO differential privacy, and the resulting encoder is transmitted and
aggregated every round. This script measures how much membership signal that
encoder leaks to an honest-but-curious server.

Two threat surfaces are attacked, for each dataset:
  (1) RELEASED model  -- the encoder inside the final aggregated model that has
      gone through Stage-1 (no DP) + Stage-2 DP-SGD fine-tuning + FedAvg.
      This is what a server actually obtains in the real pipeline.
  (2) STAGE-1 encoder -- an encoder shaped *purely* by unprivatized federated
      contrastive pretraining (no DP fine-tuning at all). This is the worst
      case Reviewer 2 points at: the most data-exposed artifact.

Attack: per-sample contrastive (InfoNCE) loss against a fixed background of
negatives, averaged over K augmentation draws. Members (in training) should
incur lower loss than non-members (held-out test split, same distribution).
We report attack AUC, balanced-accuracy advantage, and TPR @ 1% FPR.
A near-0.5 AUC means the encoder leaks little membership information.
"""

import os
import json
import copy
import random
import numpy as np

import torch
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score, roc_curve

from src.model import FedCSSLModel


# =========================
# CONFIG (mirrors run_fed_cssl_dp.py)
# =========================
DATASETS = {
    "botiot": {
        "federated_dir": "federated_data",
        "data_dir": "processed_botiot",
        "model_path": "outputs_fed_cssl_dp/final_model.pt",
    },
    "toniot": {
        "federated_dir": "federated_data_toniot",
        "data_dir": "processed_toniot",
        "model_path": "outputs_fed_cssl_dp_toniot/final_model.pt",
    },
    "edgeiiot": {
        "federated_dir": "federated_data_edgeiiot",
        "data_dir": "processed_edgeiiot",
        # No released final_model.pt was saved for Edge-IIoT (multiseed run
        # stores metrics only); the released-model surface is skipped and the
        # worst-case Stage-1-only unprivatized encoder is attacked instead.
        "model_path": "outputs_fed_cssl_dp_edgeiiot/final_model.pt",
    },
}

NUM_CLIENTS = 10
# Stage-1 federated contrastive pretraining (same hyperparams as main run)
ROUNDS = 30
CLIENT_FRACTION = 0.6
LOCAL_EPOCHS_CSSL = 1
BATCH_SIZE = 64
LR_CSSL = 1e-3
WEIGHT_DECAY = 1e-5

HIDDEN_DIM = 128
LATENT_DIM = 64
PROJ_DIM = 32
NUM_CLASSES = 2

TEMPERATURE = 0.2
AUG_NOISE_STD = 0.05
AUG_MASK_PROB = 0.1

# Attack config
MIA_MAX_MEMBERS = 2000
MIA_MAX_NONMEMBERS = 2000
MIA_NEG_POOL = 256       # fixed background negatives
MIA_AUG_DRAWS = 8        # average per-sample loss over this many augmentations
SEED = 42
SEEDS = [0, 1, 2, 3, 4]   # multi-seed for mean +/- std (matches paper's 5-seed standard)

OUTPUT_DIR = "outputs_mia"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cpu")


# =========================
# DATA
# =========================
def load_members(federated_dir):
    Xs = []
    for cid in range(NUM_CLIENTS):
        p = os.path.join(federated_dir, f"X_client_{cid}.npy")
        if os.path.exists(p):
            Xs.append(np.load(p))
    return np.concatenate(Xs, axis=0)


def load_nonmembers(data_dir):
    return np.load(os.path.join(data_dir, "X_test.npy"))


def load_client_xy(federated_dir, cid):
    X = np.load(os.path.join(federated_dir, f"X_client_{cid}.npy"))
    y = np.load(os.path.join(federated_dir, f"y_client_{cid}.npy"))
    return X, y


def subsample(X, n, rng):
    if len(X) <= n:
        return X
    idx = rng.choice(len(X), size=n, replace=False)
    return X[idx]


# =========================
# CONTRASTIVE PRIMITIVES (mirror run_fed_cssl_dp.py)
# =========================
def augment_batch(x, noise_std=AUG_NOISE_STD, mask_prob=AUG_MASK_PROB):
    x1 = x + noise_std * torch.randn_like(x)
    mask = (torch.rand_like(x) < mask_prob).float()
    x2 = x * (1.0 - mask)
    return x1, x2


def info_nce_mean(v1, v2, temperature=TEMPERATURE):
    v1 = F.normalize(v1, dim=1)
    v2 = F.normalize(v2, dim=1)
    logits = torch.matmul(v1, v2.T) / temperature
    labels = torch.arange(v1.size(0), device=v1.device)
    return F.cross_entropy(logits, labels)


# =========================
# STAGE-1-ONLY FEDERATED CONTRASTIVE PRETRAINING (no DP, no fine-tuning)
# =========================
def cssl_pretrain_local(model, X_client, device):
    model.train()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_client).float())
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.projection.parameters()),
        lr=LR_CSSL, weight_decay=WEIGHT_DECAY,
    )
    for _ in range(LOCAL_EPOCHS_CSSL):
        for (xb,) in loader:
            xb = xb.to(device)
            x1, x2 = augment_batch(xb)
            z1, z2 = model.forward_encoder(x1), model.forward_encoder(x2)
            v1, v2 = model.forward_projection(z1), model.forward_projection(z2)
            loss = info_nce_mean(v1, v2)
            opt.zero_grad()
            loss.backward()
            opt.step()


def average_weights(local_weights, local_sizes):
    total = sum(local_sizes)
    avg = copy.deepcopy(local_weights[0])
    for k in avg.keys():
        avg[k] = sum(local_weights[i][k] * (local_sizes[i] / total) for i in range(len(local_weights)))
    return avg


def train_stage1_encoder(federated_dir, input_dim, device, seed=SEED):
    """Federated contrastive pretraining only -- worst-case data-exposed encoder."""
    set_seed(seed)
    global_model = FedCSSLModel(input_dim, HIDDEN_DIM, LATENT_DIM, PROJ_DIM, NUM_CLASSES).to(device)
    all_ids = list(range(NUM_CLIENTS))
    sizes = {cid: len(load_client_xy(federated_dir, cid)[1]) for cid in all_ids}

    for rnd in range(1, ROUNDS + 1):
        m = max(1, int(CLIENT_FRACTION * NUM_CLIENTS))
        selected = random.sample(all_ids, m)
        local_w, local_s = [], []
        for cid in selected:
            Xc, _ = load_client_xy(federated_dir, cid)
            local = copy.deepcopy(global_model).to(device)
            cssl_pretrain_local(local, Xc, device)
            # aggregate encoder + projection only (the shared contrastive artifact)
            sd = {k: v for k, v in local.state_dict().items()
                  if k.startswith("encoder.") or k.startswith("projection.")}
            local_w.append(copy.deepcopy(sd))
            local_s.append(sizes[cid])
        avg = average_weights(local_w, local_s)
        gsd = global_model.state_dict()
        gsd.update(avg)
        global_model.load_state_dict(gsd)
    return global_model


# =========================
# ATTACK: per-sample contrastive loss scoring
# =========================
@torch.no_grad()
def encode_project(model, X, device):
    model.eval()
    x = torch.from_numpy(X).float().to(device)
    return model.forward_projection(model.forward_encoder(x))


@torch.no_grad()
def per_sample_scores(model, X, neg_pool_X, device, draws=MIA_AUG_DRAWS):
    """Average InfoNCE loss per sample vs a FIXED background of negatives.
    Lower loss => more 'memorized' => more member-like."""
    model.eval()
    neg_t = torch.from_numpy(neg_pool_X).float().to(device)
    # fixed negative view (one augmentation), encoded once
    nx1, _ = augment_batch(neg_t)
    vneg = F.normalize(model.forward_projection(model.forward_encoder(nx1)), dim=1)  # (B, d)

    X_t = torch.from_numpy(X).float().to(device)
    n = X_t.size(0)
    acc = torch.zeros(n, device=device)
    for _ in range(draws):
        x1, x2 = augment_batch(X_t)
        v1 = F.normalize(model.forward_projection(model.forward_encoder(x1)), dim=1)  # (n,d)
        v2 = F.normalize(model.forward_projection(model.forward_encoder(x2)), dim=1)  # (n,d)
        pos = (v1 * v2).sum(dim=1, keepdim=True) / TEMPERATURE          # (n,1)
        neg = torch.matmul(v1, vneg.T) / TEMPERATURE                   # (n,B)
        logits = torch.cat([pos, neg], dim=1)                          # (n,1+B), positive at idx 0
        loss = F.cross_entropy(logits, torch.zeros(n, dtype=torch.long, device=device), reduction="none")
        acc += loss
    return (acc / draws).cpu().numpy()


def attack_metrics(member_scores, nonmember_scores):
    # label 1 = member; signal = -loss (members have lower loss)
    y = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
    s = np.concatenate([-member_scores, -nonmember_scores])
    auc = roc_auc_score(y, s)
    if auc < 0.5:  # attacker would just flip the decision rule
        auc = 1.0 - auc
        s = -s
    fpr, tpr, _ = roc_curve(y, s)
    # TPR at ~1% FPR
    idx = np.searchsorted(fpr, 0.01, side="right") - 1
    idx = max(0, min(idx, len(tpr) - 1))
    tpr_at_1 = float(tpr[idx])
    advantage = float(np.max(tpr - fpr))  # Youden's J = balanced-accuracy advantage
    return {
        "attack_auc": float(auc),
        "advantage": advantage,
        "tpr_at_1pct_fpr": tpr_at_1,
        "n_members": int(len(member_scores)),
        "n_nonmembers": int(len(nonmember_scores)),
        "member_loss_mean": float(np.mean(member_scores)),
        "nonmember_loss_mean": float(np.mean(nonmember_scores)),
    }


def run_attack(model, members, nonmembers, neg_pool, device, tag):
    ms = per_sample_scores(model, members, neg_pool, device)
    ns = per_sample_scores(model, nonmembers, neg_pool, device)
    res = attack_metrics(ms, ns)
    print(f"  [{tag}] AUC={res['attack_auc']:.4f} | adv={res['advantage']:.4f} | "
          f"TPR@1%FPR={res['tpr_at_1pct_fpr']:.4f} | "
          f"loss member/nonmember={res['member_loss_mean']:.4f}/{res['nonmember_loss_mean']:.4f}")
    return res


def run_dataset_seed(name, cfg, seed, device):
    """One full MIA pass for one dataset at one seed."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    members_all = load_members(cfg["federated_dir"])
    nonmembers_all = load_nonmembers(cfg["data_dir"])
    input_dim = members_all.shape[1]

    members = subsample(members_all, MIA_MAX_MEMBERS, rng)
    nonmembers = subsample(nonmembers_all, MIA_MAX_NONMEMBERS, rng)
    neg_pool = subsample(nonmembers_all, MIA_NEG_POOL, rng)

    ds_res = {}
    # (1) Released model encoder (Stage-1 no-DP + Stage-2 DP-SGD + FedAvg)
    if os.path.exists(cfg["model_path"]):
        set_seed(seed)
        rel = FedCSSLModel(input_dim, HIDDEN_DIM, LATENT_DIM, PROJ_DIM, NUM_CLASSES).to(device)
        rel.load_state_dict(torch.load(cfg["model_path"], map_location=device))
        ds_res["released_model"] = run_attack(rel, members, nonmembers, neg_pool, device, f"released s{seed}")
    # (2) Stage-1-only encoder (pure unprivatized federated contrastive pretraining)
    s1 = train_stage1_encoder(cfg["federated_dir"], input_dim, device, seed=seed)
    set_seed(seed)
    ds_res["stage1_only"] = run_attack(s1, members, nonmembers, neg_pool, device, f"stage1-only s{seed}")
    return ds_res


def aggregate(per_seed):
    """per_seed: list of metric dicts -> mean/std summary."""
    keys = ["attack_auc", "advantage", "tpr_at_1pct_fpr", "member_loss_mean", "nonmember_loss_mean"]
    out = {"n_seeds": len(per_seed)}
    for k in keys:
        vals = np.array([d[k] for d in per_seed], dtype=float)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device()

    raw = {ds: {"released_model": [], "stage1_only": []} for ds in DATASETS}
    for seed in SEEDS:
        print(f"\n########## SEED {seed} ##########")
        for name, cfg in DATASETS.items():
            print(f"\n===== Dataset: {name} (seed {seed}) =====")
            ds_res = run_dataset_seed(name, cfg, seed, device)
            for surf, m in ds_res.items():
                raw[ds := name][surf].append(m)

    summary = {ds: {surf: aggregate(lst) for surf, lst in surfs.items() if lst}
               for ds, surfs in raw.items()}

    out = {"seeds": SEEDS, "per_seed": raw, "summary": summary}
    with open(os.path.join(OUTPUT_DIR, "mia_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {os.path.join(OUTPUT_DIR, 'mia_results.json')}")

    print(f"\n===== MIA SUMMARY over {len(SEEDS)} seeds (AUC; 0.5 = no leakage) =====")
    print(f"{'dataset':<10}{'surface':<16}{'AUC (mean+/-std)':<22}{'adv':<18}{'TPR@1%FPR':<18}")
    for ds, surfs in summary.items():
        for surf, m in surfs.items():
            print(f"{ds:<10}{surf:<16}"
                  f"{m['attack_auc_mean']:.4f}+/-{m['attack_auc_std']:.4f}      "
                  f"{m['advantage_mean']:.4f}+/-{m['advantage_std']:.4f}    "
                  f"{m['tpr_at_1pct_fpr_mean']:.4f}+/-{m['tpr_at_1pct_fpr_std']:.4f}")


if __name__ == "__main__":
    main()
