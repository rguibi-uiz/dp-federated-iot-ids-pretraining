"""
Aggregate multi-seed results into mean ± std tables.
Outputs:
  - outputs_multiseed/summary_botiot.json
  - outputs_multiseed/summary_toniot.json
  - outputs_multiseed/latex_table_botiot.tex
  - outputs_multiseed/latex_table_toniot.tex
  - outputs_multiseed/combined_results.json
"""

import os
import json
import numpy as np

SEEDS   = [42, 123, 456, 789, 1000]
METHODS = ["centralized", "fedavg", "fed_cssl", "fedavg_dp", "fed_cssl_dp"]
METRICS = ["accuracy", "precision", "recall", "f1", "auc", "fpr"]

METHOD_LABELS = {
    "centralized":  "Centralized",
    "fedavg":       "FedAvg",
    "fed_cssl":     "Fed-CSSL",
    "fedavg_dp":    "FedAvg+DP",
    "fed_cssl_dp":  "\\textbf{Fed-CSSL-DP}",
}

BASE = "outputs_multiseed"


def load_all(dataset):
    """Return dict: method -> list of result dicts (one per seed)."""
    results = {}
    for method in METHODS:
        runs = []
        for seed in SEEDS:
            path = os.path.join(BASE, dataset, method, f"seed_{seed}", "results.json")
            if not os.path.exists(path):
                print(f"  [WARN] missing: {path}")
                continue
            with open(path) as f:
                runs.append(json.load(f))
        results[method] = runs
    return results


def compute_stats(runs, metric):
    vals = [r[metric] for r in runs if r.get(metric) is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def fmt(mean, std, decimals=4):
    if mean is None:
        return "N/A"
    fmt_str = f"{{:.{decimals}f}}"
    return f"{fmt_str.format(mean)} $\\pm$ {fmt_str.format(std)}"


def fmt_eps(runs):
    vals = [r["epsilon"] for r in runs if "epsilon" in r]
    if not vals:
        return "--"
    m, s = np.mean(vals), np.std(vals)
    return f"{m:.2f} $\\pm$ {s:.2f}"


def build_latex_table(dataset, results):
    has_dp = {m: any("epsilon" in r for r in results[m]) for m in METHODS}

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    caption_ds = {"botiot": "Bot-IoT", "toniot": "TON-IoT",
                  "edgeiiot": "Edge-IIoTset"}.get(dataset, dataset)
    lines.append(
        f"\\caption{{Performance comparison on the {caption_ds} dataset "
        r"(mean $\pm$ std over 5 seeds; final-round model release)."
        r" Bold denotes the proposed method. Best private F1 highlighted."
        r" $\varepsilon_{\mathrm{worst}}$ denotes the per-client worst-case"
        r" privacy budget after RDP composition over all federated rounds"
        r" ($\delta=10^{-5}$).}"
    )
    lines.append(f"\\label{{tab:results_{dataset}_multiseed}}")
    lines.append(r"\begin{tabular}{lcccccc@{\hspace{4pt}}c}")
    lines.append(r"\hline")
    lines.append(
        r"\textbf{Method} & \textbf{Accuracy} & \textbf{Precision} "
        r"& \textbf{Recall} & \textbf{F1-score} "
        r"& \textbf{AUC} & \textbf{FPR} & $\boldsymbol{\varepsilon_{\mathrm{worst}}}$ \\"
    )
    lines.append(r"\hline")

    # Find best private F1 to highlight
    private_methods = ["fedavg_dp", "fed_cssl_dp"]
    best_private_f1 = -1.0
    best_private_method = None
    for m in private_methods:
        runs = results[m]
        mean_f1, _ = compute_stats(runs, "f1")
        if mean_f1 is not None and mean_f1 > best_private_f1:
            best_private_f1 = mean_f1
            best_private_method = m

    for method in METHODS:
        runs = results[method]
        if not runs:
            continue

        cells = []
        for metric in METRICS:
            mean, std = compute_stats(runs, metric)
            d = 4
            cell = fmt(mean, std, decimals=d)
            # Bold the best private F1
            if metric == "f1" and method == best_private_method:
                cell = f"\\textbf{{{fmt(mean, std, decimals=d)}}}"
            cells.append(cell)

        eps_cell = fmt_eps(runs)
        label = METHOD_LABELS.get(method, method)
        row = f"{label} & " + " & ".join(cells) + f" & {eps_cell} \\\\"
        lines.append(row)

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def build_summary(dataset, results):
    summary = {}
    for method in METHODS:
        runs = results[method]
        entry = {"n_seeds": len(runs)}
        for metric in METRICS:
            mean, std = compute_stats(runs, metric)
            entry[metric] = {"mean": mean, "std": std}
        eps_vals = [r["epsilon"] for r in runs if "epsilon" in r]
        if eps_vals:
            entry["epsilon"] = {
                "mean": float(np.mean(eps_vals)),
                "std":  float(np.std(eps_vals)),
            }
        summary[method] = entry
    return summary


def print_table(dataset, results):
    print(f"\n{'='*80}")
    print(f"  {dataset.upper()} — Multi-Seed Results (mean ± std, n=5)")
    print(f"{'='*80}")
    header = f"{'Method':<20} {'F1':>10} {'AUC':>10} {'FPR':>10} {'ε':>8}"
    print(header)
    print("-" * 62)
    for method in METHODS:
        runs = results[method]
        if not runs:
            print(f"{method:<20}  [no data]")
            continue
        f1_m,  f1_s  = compute_stats(runs, "f1")
        auc_m, auc_s = compute_stats(runs, "auc")
        fpr_m, fpr_s = compute_stats(runs, "fpr")
        eps_vals = [r["epsilon"] for r in runs if "epsilon" in r]
        eps_str = f"{np.mean(eps_vals):.2f}±{np.std(eps_vals):.2f}" if eps_vals else "  --"
        print(
            f"{method:<20} "
            f"{f1_m:.4f}±{f1_s:.4f}  "
            f"{auc_m:.4f}±{auc_s:.4f}  "
            f"{fpr_m:.4f}±{fpr_s:.4f}  "
            f"{eps_str}"
        )


def main():
    os.makedirs(BASE, exist_ok=True)
    combined = {}

    for dataset in ["botiot", "toniot", "edgeiiot"]:
        print(f"\nProcessing {dataset}...")
        results = load_all(dataset)

        # Print to console
        print_table(dataset, results)

        # Build and save summary JSON
        summary = build_summary(dataset, results)
        combined[dataset] = summary
        with open(os.path.join(BASE, f"summary_{dataset}.json"), "w") as f:
            json.dump(summary, f, indent=2)

        # Build and save LaTeX table
        latex = build_latex_table(dataset, results)
        tex_path = os.path.join(BASE, f"latex_table_{dataset}.tex")
        with open(tex_path, "w") as f:
            f.write(latex)
        print(f"\n  LaTeX table saved: {tex_path}")

    with open(os.path.join(BASE, "combined_results.json"), "w") as f:
        json.dump(combined, f, indent=2)

    print(f"\nAll summaries saved to {BASE}/")


if __name__ == "__main__":
    main()
