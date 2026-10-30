# Machine-disjoint evaluation: dataset feasibility audit (Stage 1, before any training)

Script: `experiments/machine_disjoint/feasibility.py` → `results/machine_disjoint/feasibility.json`.
Input: the cleaned benchmark `data_clean/<ds>` (train and test pooled; the same deduplicated, class-balanced data as the paper) and, for attack families, the raw CSVs.

## 1. Grouping metadata available

| Dataset | Identifier columns in raw data | Used as model input? | Device / host IDs? |
|---|---|---|---|
| TON-IoT (network) | `src_ip`, `dst_ip`, ports, `ts` | No (dropped in `prepare_clean.py`) | None |
| Bot-IoT | `saddr`, `daddr`, ports, `stime`/`ltime`, `pkSeqID`; `smac`, `dmac`, `soui`, `doui`, `sco`, `dco` | IPs/ports/times: no. MAC/OUI/country columns are empty in every cleaned row (dropped as >50% missing) | None usable |
| Edge-IIoTset | `ip.src_host`, `ip.dst_host`, ARP addresses, ports | No | None |

No dataset provides a physical-device or capture-session identifier in the flow records. The only grouping key is the **source IP address**. In a testbed an IP can be a VM, a container (TON-IoT `172.17.0.x` are Docker-default addresses), a gateway (`.1`), an external server (public addresses), or a spoofed address. We did not verify host roles against the dataset documentation, so the precise term used throughout is **source-IP-disjoint ("unseen source hosts")**, not device-disjoint.

## 2. Group structure (cleaned benchmark, all source addresses)

| Dataset | Rows | Groups | Benign-containing | Attack-containing | Mixed | Groups ≥100 rows | Singletons |
|---|---|---|---|---|---|---|---|
| Edge-IIoTset | 47,897 | 3,465 | 8 | 3,459 | 2 | 4 | 3,459 |
| TON-IoT | 47,368 | 48 | 40 | 12 | 4 | 28 | 1 |
| Bot-IoT | 19,079 | 28 | 28 | 6 | 6 | 13 | 4 |

Concentration (share of all benign / attack rows held by the largest 1, 3 and 5 groups):
- Edge-IIoTset: benign 0.42 / 1.00 / 1.00; attack 0.49 / 0.86 / 0.86.
- TON-IoT: benign 0.13 / 0.38 / 0.56; attack 0.46 / 0.94 / 0.98.
- Bot-IoT: benign 0.29 / 0.58 / 0.70; attack 0.25 / 0.76 / 1.00.

## 3. Label–group confounding

- **Edge-IIoTset.** Benign rows come from `192.168.0.128` (10,052; mixed host), `192.168.0.101` (9,794), the non-IP group `0` (4,093) and 7 rows from `192.168.0.1`. Attacks come from `192.168.0.128`, `192.168.0.170` (8,766, attack only), and 3,457 singleton addresses (spoofed flood sources, one row each). The two attacker hosts run nearly the same attack suite (raw `Attack_type` counts).
- **TON-IoT.** 94% of attack rows come from three addresses, `192.168.1.30`, `.31` and `.32`, each with its own attack mix: `.30` dos/ddos/scanning/injection/password; `.31` injection/password/scanning/ddos/dos/mitm; `.32` scanning/xss. Minor attack sources: `.193` (654 rows; backdoor/ransomware, mostly benign traffic), `.33`/`.37` (ransomware), `.39` (dos), `.36` (xss), `.34` (mitm), `.38`. About 36 hosts are benign only. **The test attacker therefore determines the attack families in the test set.**
- **Bot-IoT.** All attacks come from four addresses, `192.168.100.147`–`.150` (~2,400 attack and ~600 benign rows each). Their raw attack-category mixes are almost identical (DDoS, DoS, reconnaissance, rare theft). Victims `.3` and `.5` hold 10 and 1 attack rows.

Any source-IP split therefore separates "attacker hosts" from "benign hosts". A model can partly learn host roles, and this cannot be avoided with these benchmarks. It is reported as a restriction, not hidden.

## 4. Feature checks

- No source/destination IP, port, timestamp, flow-ID or MAC column is a model input in any dataset.
- **Label leak found (Bot-IoT).** The column `subcategory ` (trailing space in the raw header) escaped the drop list and is a model input in all Bot-IoT experiments of the submission candidate. It is a deterministic copy of the label: value 2 for every benign row, values {0, 3, 4, 5, 6} for attacks. A scan of every feature in all three datasets found no other feature whose values map to a single class. Details are in `CRITICAL_botiot_label_leak.md`. The new experiment removes this column, a fixed rule decided before training.
- Possible indirect host signals: Bot-IoT `seq` (Argus record sequence), and Edge-IIoTset `tcp.seq`/`tcp.ack_raw`/`tcp.checksum`. These are kept as in the paper, since they are not identifiers by definition.

## 5. Verdicts

| Dataset | Verdict | Reason |
|---|---|---|
| Edge-IIoTset | **NOT FEASIBLE** | A three-way disjoint split needs benign traffic in the public, private and test partitions. Only two attributable benign hosts with more than 7 rows exist (`.128`, `.101`). The non-IP group `0` cannot be attributed to any machine and may contain frames from the test hosts. Spoofed singleton sources are not machines. |
| TON-IoT | **FEASIBLE WITH RESTRICTIONS** | Many benign hosts. Three major attacker addresses allow three outer splits, each holding out one attacker. Restrictions: one attacker address per test set, so attack families differ between splits; few benign test hosts (4–5 per split); source IP is not a device. |
| Bot-IoT | **FEASIBLE WITH RESTRICTIONS** | Four attacker addresses with similar attack mixes allow four outer splits. Restrictions: the label-leaking column must be removed (so results are not comparable with the paper's Bot-IoT numbers); attacker hosts also emit benign traffic; benign test hosts are few. |

The prioritized Edge-IIoTset cannot support the evaluation. TON-IoT is the primary dataset, and Bot-IoT (leak removed) is secondary.
