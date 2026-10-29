"""Figure: seed-paired AUC differences on unseen source hosts, per outer split (from results/machine_disjoint/runs).

    python experiments/machine_disjoint/make_figure.py   # writes results/machine_disjoint/fig_machine_disjoint.pdf
"""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "paper"))
from make_figures import GRID, INK, MARK, MUTED, SLOT  # noqa: E402,F401  (same style as the paper figures)

S = json.load(open("results/machine_disjoint/summary.json"))
RUNS = "results/machine_disjoint/runs"
NAMES = {"toniot": "TON-IoT", "botiot": "Bot-IoT (leaking column removed)"}
COMPS = [("delta_init", "Public+DP − DP scratch"), ("delta_private", "Public+DP − public only"),
         ("nonprivate_minus_scratch", "Non-private − DP scratch")]


def seed_diffs(ds, k, a, b):
    seeds = S[ds]["seeds"]
    return [json.load(open(f"{RUNS}/{ds}/split{k}/{a}/seed_{s}.json"))["auc"]
            - json.load(open(f"{RUNS}/{ds}/split{k}/{b}/seed_{s}.json"))["auc"] for s in seeds]


fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, ds in zip(axes, ["toniot", "botiot"]):
    K = S[ds]["splits"]
    for j, (name, label) in enumerate(COMPS):
        for e, eps in enumerate((3, 8)):
            c = S[ds]["comparisons"][f"eps{eps}/{name}"]
            x0 = j * 3 + e
            for k in range(K):
                x = x0 + (k - (K - 1) / 2) * 0.12
                d = seed_diffs(ds, k, c["a"], c["b"])
                ax.scatter([x] * len(d), d, s=6, color=SLOT[j], alpha=0.35, linewidths=0)
                ax.scatter([x], [np.mean(d)], s=16, color=SLOT[j], marker=MARK[j], edgecolors="white", linewidths=0.5,
                           zorder=3, label=label if (e == 0 and k == 0) else None)
            ax.plot([x0 - 0.3, x0 + 0.3], [c["mean_over_splits"]] * 2, color=INK, linewidth=1.2)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks([j * 3 + e for j in range(3) for e in (0, 1)])
    ax.set_xticklabels(["ε=3", "ε=8"] * 3)
    ax.set_title(NAMES[ds], fontsize=8)
axes[0].set_ylabel("ROC-AUC difference (unseen hosts)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
fig.text(0.5, -0.04, "Large marker: split mean over 5 seeds; small: individual seeds; bar: mean over outer splits.",
         ha="center", fontsize=7, color=MUTED)
fig.savefig("results/machine_disjoint/fig_machine_disjoint.pdf")
fig.savefig("results/machine_disjoint/fig_machine_disjoint.png", dpi=150)
print("ok")
