# Provenance of the NetFlow-v3 datasets (revision R1, Part D)

The cross-dataset experiment (manuscript Section 7.4, Table 15) uses the NetFlow-v3 versions of ToN-IoT and BoT-IoT.
The datasets are third-party data and are **not redistributed** in File S1; obtain them from the official source and
check the hashes below.

## Source
- Landing page: https://staff.itee.uq.edu.au/marius/NIDS_datasets/ (section "NetFlow V3"), University of Queensland.
- Each file is delivered as a BagIt bag from the UQ Research Data Manager (RDM), record `NFV3DATA-A11964`.
  - RAiD: https://hdl.handle.net/102.100.100/602564
  - Full metadata and licence: https://espace.library.uq.edu.au/view/UQ:73c4ebc
  - Bagging date: 2025-02-28 (from `bag-info.txt`).
- Dataset paper: M. Luay, S. Layeghy, S. Hosseininoorbin, M. Sarhan, N. Moustafa, M. Portmann, *Temporal Analysis of
  NetFlow Datasets for Network Intrusion Detection Systems*, arXiv:2503.04404 (cited in the manuscript).
- Download date used in this study: 2026-12-10.

## Files and hashes (SHA-1, from the bags' `manifest-sha1.txt`, re-computed locally and identical)
| File | Bag identifier | Size (bytes) | SHA-1 |
|---|---|---|---|
| `data/NF-BoT-IoT-v3.csv` | `d509c9db7490cf92_NFV3DATA-A11964_A11964` | 3,817,527,532 | `357cc7ffe46ef57ba8193a58d7a66eff5cf44db8` |
| `data/NF-ToN-IoT-v3.csv` | `02934b58528a226b_NFV3DATA-A11964_A11964` | 5,302,886,266 | `24854ca3072ab7c2ade9ebfb202345a666a94cfe` |
| `data/NetFlow_v3_Features.csv` (same in both bags) | — | 2,935 | `d028597391217f78df3db31c1dbd96805203196f` |

## Row counts (checked against Table 2 of the dataset paper)
| Dataset | Malicious flows | Benign flows | Total |
|---|---|---|---|
| NF-ToN-IoT-v3 | 10,728,046 | 16,792,214 | 27,520,260 |
| NF-BoT-IoT-v3 | 16,881,819 | 51,989 | 16,933,808 |
Our cleaning reports (`data_netflow/<name>/report.json`, produced by `data_prep/prepare_netflow.py`) give the same counts.

## Origin of the traffic
According to the dataset paper, both original datasets (ToN-IoT and BoT-IoT) were created by the Australian Centre for
Cyber Security (ACCS), UNSW Canberra, in different testbeds; the NetFlow-v3 versions were produced by the University of
Queensland from the original PCAP files with the nProbe flow exporter (ntop), with the same 53 NetFlow features plus the
labels `Label` and `Attack`. The two datasets are therefore distinct captures and testbeds, but they share an institution
and a feature-extraction pipeline; the manuscript describes them in these terms.

## Feature schema and preprocessing (as used)
- Dropped as identifiers: `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`, `FLOW_START_MILLISECONDS`,
  `FLOW_END_MILLISECONDS`, `DNS_QUERY_ID`; dropped as a label: `Attack`; label = `Label`. 46 features remain
  (`data_netflow/<name>/features.json`; identical for both datasets).
- Exact duplicates and feature vectors with both labels removed before any split. Benign flows kept in full; for
  NF-BoT-IoT-v3, attack vectors subsampled by a hash of the feature vector (1 in 64, all copies kept or dropped
  together); for NF-ToN-IoT-v3 all attack vectors kept.
- Non-finite values (617 infinite and 95 missing entries in NF-BoT-IoT-v3, none in NF-ToN-IoT-v3) are treated as missing
  and imputed with the median of the public pool.
- Class-balanced cleaned pools: 10,464 records per class for NF-BoT-IoT-v3 (10,840 distinct benign flows) and 40,000 per
  class for NF-ToN-IoT-v3.
- Exact feature-vector overlap between the two cleaned pools: 1 vector (`reports/revision_r1/netflow_feature_scan.json`).
- Single-feature separability: NF-BoT-IoT-v3 reaches AUC 0.977 with `DST_TO_SRC_SECOND_BYTES` alone (same file).

## Deviation from the revision plan
The plan (`reports/PREDECLARED_revision_r1.md`, commit 0991dd7) named the NetFlow-v2 release. The v2 files could not be
obtained in time; v3 was downloaded on 2026-12-10, before any cross-dataset run, and is used instead.
