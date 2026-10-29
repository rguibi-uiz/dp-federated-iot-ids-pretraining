"""Paper figures, computed from the committed run outputs. Run from the repo root:

    python paper/make_figures.py
"""

import json

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical slots (light mode): blue, orange, aqua. Marker shape is a second encoding.
SLOT = ["#2a78d6", "#eb6834", "#1baf7a"]
MARK = ["o", "s", "^"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DATASETS = ["edgeiiot", "toniot", "botiot"]
NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "botiot": "Bot-IoT"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def load(path, metric):
    return json.load(open(path))[metric]


def paired_ci(a_paths, b_paths, metric="auc"):
    a = np.array([load(p, metric) for p in a_paths])
    b = np.array([load(p, metric) for p in b_paths])
    d = a - b
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), h


def seeds(root, tag, rng):
    return [f"{root}/{tag}/seed_{s}.json" for s in rng]


def forest():
    """ΔAUC with 95% CI for every main comparison, one row per comparison, one marker per dataset."""
    r10 = range(10)
    rows_a = [
        ("Contrastive, every round, 20%", lambda ds: (seeds(f"outputs/{ds}/lf0.2", "fed_cssl_dp_s1", r10),
                                                 seeds(f"outputs/{ds}/lf0.2", "fedavg_dp_s1", r10))),
        ("Contrastive, every round, 10%", lambda ds: (seeds(f"outputs/{ds}/lf0.1", "fed_cssl_dp_s1", r10),
                                                 seeds(f"outputs/{ds}/lf0.1", "fedavg_dp_s1", r10))),
        ("Contrastive, every round, 5%", lambda ds: (seeds(f"outputs/{ds}/lf0.05", "fed_cssl_dp_s1", r10),
                                                seeds(f"outputs/{ds}/lf0.05", "fedavg_dp_s1", r10))),
        ("Contrastive, warm-up 5, 20%", lambda ds: (seeds(f"outputs/{ds}/lf0.2", "fed_cssl_dp_w5_s1", r10),
                                               seeds(f"outputs/{ds}/lf0.2", "fedavg_dp_s1", r10))),
        ("Masked reconstr., every round, 20%", lambda ds: (seeds(f"outputs/{ds}/lf0.2", "fed_mfr_dp_s1", r10),
                                                            seeds(f"outputs/{ds}/lf0.2", "fedavg_dp_s1", r10))),
        ("Masked reconstr., warm-up 5, 20%", lambda ds: (seeds(f"outputs/{ds}/lf0.2", "fed_mfr_dp_w5_s1", r10),
                                                          seeds(f"outputs/{ds}/lf0.2", "fedavg_dp_s1", r10))),
        ("Contrastive, warm-up 5, 5% (n=30)", lambda ds: (seeds(f"outputs/{ds}/lf0.05", "fed_cssl_dp_w5_s1", range(100, 130)),
                                                     seeds(f"outputs/{ds}/lf0.05", "fedavg_dp_s1", range(100, 130)))),
    ]
    r200, r300 = range(200, 210), range(300, 310)
    rows_b = [
        ("Random 5% pool, vs scratch", lambda ds: (seeds(f"outputs_public_confirm_v2/{ds}_rand0.05", "pub_sup_eps3", r200),
                                                    seeds(f"outputs_public_confirm_v2/{ds}_rand0.05", "scratch_eps3", r200))),
        ("Random 20% pool, vs scratch", lambda ds: (seeds(f"outputs_public_confirm_v2/{ds}_rand0.2", "pub_sup_eps3", r200),
                                                     seeds(f"outputs_public_confirm_v2/{ds}_rand0.2", "scratch_eps3", r200))),
        ("Other machines, vs scratch", lambda ds: (seeds(f"outputs_public_srcip_v2/{ds}", "pub_sup_eps3", r300),
                                                    seeds(f"outputs_public_srcip_v2/{ds}", "scratch_eps3", r300))),
        ("Other machines, vs public only", lambda ds: (seeds(f"outputs_public_srcip_v2/{ds}", "pub_sup_eps3", r300),
                                                        seeds(f"outputs_public_srcip_v2/{ds}", "public_only", r300))),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"wspace": 1.0})
    panels = [(axes[0], rows_a, "(a) Self-supervised pretraining minus FedAvg+DP"),
              (axes[1], rows_b, "(b) Public supervised pretraining + DP (ε = 3, corrected)")]
    for ax, rows, title in panels:
        for i, (label, paths) in enumerate(rows):
            for j, ds in enumerate(DATASETS):
                m, h = paired_ci(*paths(ds))
                y = i + (j - 1) * 0.22
                ax.errorbar(m, y, xerr=h, fmt=MARK[j], color=SLOT[j], ms=4.5, lw=1.2, capsize=0,
                            mec="white", mew=0.6, label=NAMES[ds] if i == 0 else None)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel("Paired ΔAUC (mean, 95% CI)")
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.25, -0.33), ncol=3)
    fig.savefig("paper/figures/fig_forest.pdf")
    plt.close(fig)


def curves():
    """Mean test AUC per round at 20% labels (shaded: ±1 sd over 10 seeds)."""
    series = [("fedavg_dp_s1", "FedAvg+DP"), ("fed_cssl_dp_s1", "Contrastive every round"),
              ("fed_cssl_dp_w5_s1", "Contrastive warm-up (5 rounds)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.3})
    for ax, ds in zip(axes, DATASETS):
        for j, (tag, label) in enumerate(series):
            h = np.array([[r["auc"] for r in json.load(open(p))["history"]]
                          for p in seeds(f"outputs/{ds}/lf0.2", tag, range(10))])
            x = np.arange(1, h.shape[1] + 1)
            ax.plot(x, h.mean(0), color=SLOT[j], lw=2, marker=MARK[j], markevery=5, ms=4,
                    mec="white", mew=0.6, label=label)
            ax.fill_between(x, h.mean(0) - h.std(0, ddof=1), h.mean(0) + h.std(0, ddof=1),
                            color=SLOT[j], alpha=0.12, lw=0)
        ax.set_title(NAMES[ds], loc="left", fontsize=8, color=INK)
        ax.set_xlabel("Communication round")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test AUC")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=3)
    fig.savefig("paper/figures/fig_curves.pdf")
    plt.close(fig)


def srcip():
    """AUC (mean, 95% CI) when the public pool comes from other source machines, ε = 3."""
    methods = [("public_only", "Public\nonly"), ("scratch_eps3", "DP\nscratch"),
               ("pub_sup_eps3", "Public\n+ DP"), ("fedavg", "Non-\nprivate")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1), gridspec_kw={"wspace": 0.45})
    for ax, ds in zip(axes, DATASETS):
        for i, (tag, _) in enumerate(methods):
            v = np.array([load(p, "auc") for p in seeds(f"outputs_public_srcip_v2/{ds}", tag, range(300, 310))])
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.errorbar(i, v.mean(), yerr=h, fmt="o", color=SLOT[0], ms=5, lw=1.2, mec="white", mew=0.6)
            ax.annotate(f"{v.mean():.4f}", (i, v.mean()), xytext=(3, -10), textcoords="offset points",
                        fontsize=6, color=MUTED, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85), zorder=5)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m[1] for m in methods], fontsize=6.5)
        ax.set_xlim(-0.5, len(methods) - 0.3)
        ax.set_title(NAMES[ds], loc="left", fontsize=8, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test AUC")
    fig.savefig("paper/figures/fig_srcip.pdf")
    plt.close(fig)


if __name__ == "__main__":
    forest()
    curves()
    srcip()
    print("figures written to paper/figures/")
