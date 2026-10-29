# Computational and communication costs (E4)

Measured on this workstation (Intel Core Ultra 9 185H, one CPU thread; GPU: NVIDIA GeForce RTX 4060 Laptop GPU, not used for these numbers). **No IoT hardware was used**; the single-thread CPU numbers only approximate a gateway core. Communication counts the full model state averaged by the server (projection head included), float32, 6 clients per round, upload + download.

| Dataset | Parameters | Model size (MB) | Update (KB) | Per round (MB) | 30 rounds (MB) | Inference (ms/flow) | Local epoch, 3000 records (s): plain / DP | DP overhead |
|---|---|---|---|---|---|---|---|---|
| Edge-IIoTset | 34,978 | 0.133 | 136.6 | 1.60 | 48.0 | 0.023 | 0.037 / 0.244 | 6.6× |
| TON-IoT | 35,746 | 0.136 | 139.6 | 1.64 | 49.1 | 0.023 | 0.039 / 0.250 | 6.3× |
| Bot-IoT | 33,698 | 0.129 | 131.6 | 1.54 | 46.3 | 0.025 | 0.039 / 0.256 | 6.6× |

Peak resident memory of the measurement process (PyTorch + Opacus included): 785 MB; this is a process-level upper bound, not the model's footprint.
