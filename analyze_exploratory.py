"""Reports for the exploratory additions E1-E4 (reports/PLAN_2026-10-27_audit_corrections.md).

    python analyze_exploratory.py
Writes reports/ssl_baseline_study.md, reports/non_iid_sensitivity.md, reports/deployment_costs.md and
reports/exploratory_summary.json (used by paper tables). p-values are unadjusted and descriptive.
"""

import json

import numpy as np
from scipy import stats

NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "botiot": "Bot-IoT"}
VARIANTS = [("fedavg_dp_s1", "FedAvg+DP (no pretraining)"), ("fed_cssl_dp_s1", "Contrastive, every round"),
            ("fed_cssl_dp_w5_s1", "Contrastive, warm-up 5"), ("fed_mfr_dp_s1", "Masked reconstruction, every round"),
            ("fed_mfr_dp_w5_s1", "Masked reconstruction, warm-up 5")]


def vals(path_fmt, seeds, key):
    return np.array([json.load(open(path_fmt.format(s)))[key] for s in seeds])


def ssl(summary):
    rows = []
    for ds in NAMES:
        base = vals(f"outputs/{ds}/lf0.2/fedavg_dp_s1/seed_{{}}.json", range(10), "auc")
        for tag, lab in VARIANTS:
            a = vals(f"outputs/{ds}/lf0.2/{tag}/seed_{{}}.json", range(10), "auc")
            f1 = vals(f"outputs/{ds}/lf0.2/{tag}/seed_{{}}.json", range(10), "f1")
            d = a - base
            rows.append({"dataset": ds, "variant": tag, "label": lab, "auc": float(a.mean()), "auc_sd": float(a.std(ddof=1)),
                         "f1": float(f1.mean()), "delta": float(d.mean()),
                         "p": float(stats.ttest_rel(a, base).pvalue) if tag != "fedavg_dp_s1" else None})
    probe = {}
    for ds in NAMES:
        for enc in ("random", "contrastive", "masked_reconstruction", "supervised"):
            v = vals(f"outputs_probe/{ds}/{enc}/seed_{{}}.json", range(5), "auc")
            probe[f"{ds}/{enc}"] = {"auc": float(v.mean()), "sd": float(v.std(ddof=1))}
    summary["ssl"], summary["probe"] = rows, probe
    lines = ["# Second self-supervised objective and linear probe (exploratory)\n",
             "## E1: DP fine-tuning after self-supervised pretraining (20% labels, σ = 1, 10 seeds)\n",
             "Paired against FedAvg+DP on the same seeds and pools; unadjusted p-values, descriptive only.\n",
             "| Dataset | Variant | AUC (mean ± sd) | ΔAUC vs FedAvg+DP | p | F1 |", "|---|---|---|---|---|---|"]
    for r in rows:
        p = "—" if r["p"] is None else f"{r['p']:.3g}"
        lines.append(f"| {NAMES[r['dataset']]} | {r['label']} | {r['auc']:.4f} ± {r['auc_sd']:.4f} | {r['delta']:+.4f} | {p} | {r['f1']:.4f} |")
    lines += ["\n## E2: linear probe on frozen federated encoders (non-private, 5 seeds)\n",
              "| Dataset | Random encoder | Contrastive | Masked reconstruction | Supervised FedAvg |", "|---|---|---|---|---|"]
    for ds in NAMES:
        c = [f"{probe[f'{ds}/{e}']['auc']:.4f} ± {probe[f'{ds}/{e}']['sd']:.4f}"
             for e in ("random", "contrastive", "masked_reconstruction", "supervised")]
        lines.append(f"| {NAMES[ds]} | " + " | ".join(c) + " |")
    open("reports/ssl_baseline_study.md", "w").write("\n".join(lines) + "\n")


def alpha(summary):
    rows = []
    for a, root in (("0.1", "outputs_alpha/edgeiiot_a0.1"), ("0.5", "outputs_public_confirm_v2/edgeiiot_rand0.05"),
                    ("1", "outputs_alpha/edgeiiot_a1")):
        r = {m: vals(f"{root}/{m}/seed_{{}}.json", range(200, 210), "auc") for m in ("scratch_eps3", "pub_sup_eps3", "public_only")}
        sig = vals(f"{root}/scratch_eps3/seed_{{}}.json", range(200, 210), "sigma")
        rows.append({"alpha": a, **{m: [float(v.mean()), float(v.std(ddof=1))] for m, v in r.items()},
                     "sigma": float(sig.mean()), "d_init": float((r["pub_sup_eps3"] - r["scratch_eps3"]).mean()),
                     "d_private": float((r["pub_sup_eps3"] - r["public_only"]).mean())})
    summary["alpha"] = rows
    lines = ["# Sensitivity to client heterogeneity (exploratory)\n",
             "Edge-IIoTset, random 5% public pool, public-only preprocessing, ε = 3 (σ re-calibrated per run), "
             "seeds 200–209. α = 0.5 is the corrected re-run R1.\n",
             "| Dirichlet α | Mean σ | DP scratch | Public + DP | Public only | Δ_init | Δ_private |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['alpha']} | {r['sigma']:.2f} | {r['scratch_eps3'][0]:.4f} ± {r['scratch_eps3'][1]:.4f} | "
                     f"{r['pub_sup_eps3'][0]:.4f} ± {r['pub_sup_eps3'][1]:.4f} | {r['public_only'][0]:.4f} | "
                     f"{r['d_init']:+.4f} | {r['d_private']:+.4f} |")
    open("reports/non_iid_sensitivity.md", "w").write("\n".join(lines) + "\n")


def costs(summary):
    c = json.load(open("reports/deployment_costs.json"))
    summary["costs"] = c
    lines = ["# Computational and communication costs (E4)\n",
             f"Measured on this workstation (Intel Core Ultra 9 185H, one CPU thread; GPU: {c['machine']['gpu']}, not used "
             "for these numbers). **No IoT hardware was used**; the single-thread CPU numbers only approximate a "
             "gateway core. Communication counts the full model state averaged by the server (projection head "
             "included), float32, 6 clients per round, upload + download.\n",
             "| Dataset | Parameters | Model size (MB) | Update (KB) | Per round (MB) | 30 rounds (MB) | Inference (ms/flow) | "
             "Local epoch, 3000 records (s): plain / DP | DP overhead |", "|---|---|---|---|---|---|---|---|---|"]
    for ds in NAMES:
        r = c[ds]
        lines.append(f"| {NAMES[ds]} | {r['parameters_total']:,} | {r['model_size_mb_float32']:.3f} | {r['update_size_kb_float32']:.1f} | "
                     f"{r['communication_per_round_mb']:.2f} | {r['communication_30_rounds_mb']:.1f} | "
                     f"{r['inference_latency_ms_batch1_cpu1']:.3f} | {r['local_epoch_s_3000_records_plain']:.3f} / "
                     f"{r['local_epoch_s_3000_records_dp']:.3f} | {r['dp_overhead_factor']:.1f}× |")
    lines.append(f"\nPeak resident memory of the measurement process (PyTorch + Opacus included): {c['peak_rss_mb']:.0f} MB; "
                 "this is a process-level upper bound, not the model's footprint.")
    open("reports/deployment_costs.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    s = {}
    ssl(s)
    alpha(s)
    costs(s)
    json.dump(s, open("reports/exploratory_summary.json", "w"), indent=1)
    for f in ("ssl_baseline_study", "non_iid_sensitivity", "deployment_costs"):
        print(open(f"reports/{f}.md").read())
