"""E4: computational and communication costs of the model, measured on this workstation.

No IoT hardware is used; CPU numbers are single-threaded to approximate a small gateway core.
Writes reports/deployment_costs.json.

    python scripts/measure_costs.py
"""

import json
import platform
import resource
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from fedcssl.train import HP, supervised  # noqa: E402
from src.model import FedCSSLModel  # noqa: E402


def timed(fn, reps):
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return statistics.median(out)


def main():
    torch.set_num_threads(1)
    res = {"machine": {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
                       "torch": torch.__version__, "threads": 1,
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    for ds in ("edgeiiot", "toniot", "botiot"):
        d = int(np.load(f"data_clean/{ds}/X_train.npy", mmap_mode="r").shape[1])  # input features
        torch.manual_seed(0)
        m = FedCSSLModel(d, HP["hidden_dim"], HP["latent_dim"], HP["proj_dim"], 2)
        total = sum(p.numel() for p in m.parameters())
        shared = total  # fedcssl.train.average() averages the full state_dict, projection head included
        m.eval()
        x1, xb = torch.randn(1, d), torch.randn(1024, d)
        with torch.no_grad():
            lat1 = timed(lambda: m(x1), 2000)
            latb = timed(lambda: m(xb), 200)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(3000, d)).astype(np.float32)
        y = (X[:, 0] > 0).astype(np.int64)
        t_plain = timed(lambda: supervised(FedCSSLModel(d, 128, 64, 32, 2), X, y), 5)
        t_dp = timed(lambda: supervised(FedCSSLModel(d, 128, 64, 32, 2), X, y, dp={"sigma": 1.0}), 5)
        bytes_shared = shared * 4
        res[ds] = {
            "input_features": d, "parameters_total": total, "parameters_transmitted": shared,
            "model_size_mb_float32": total * 4 / 2**20,
            "update_size_kb_float32": bytes_shared / 1024,
            "communication_per_round_mb": 6 * 2 * bytes_shared / 2**20,   # 6 clients, upload + download
            "communication_30_rounds_mb": 30 * 6 * 2 * bytes_shared / 2**20,
            "inference_latency_ms_batch1_cpu1": lat1 * 1e3,
            "inference_throughput_flows_per_s_cpu1": 1024 / latb,
            "local_epoch_s_3000_records_plain": t_plain, "local_epoch_s_3000_records_dp": t_dp,
            "dp_overhead_factor": t_dp / t_plain,
        }
        print(ds, {k: round(v, 4) if isinstance(v, float) else v for k, v in res[ds].items()})
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    json.dump(res, open("reports/deployment_costs.json", "w"), indent=1)


if __name__ == "__main__":
    main()
