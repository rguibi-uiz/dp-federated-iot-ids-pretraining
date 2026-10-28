# Dataset provenance

| Dataset | Source file(s) used | Records | Official release | Note |
|---|---|---|---|---|
| Bot-IoT (Koroniotis et al., UNSW Canberra) | `data/bot_iot_full/*.csv` (74 files, 14 GB) | loaded: all 9,543 normal + 3,000 attacks sampled per file = 231,543 | 74 CSV files | normal count matches the full release |
| TON-IoT network (Moustafa et al., UNSW Canberra) | `data/toniots/train_test_network.csv` | 211,043 = 50,000 normal + 161,043 attack | Official authors' folder (TON_IoT datasets → Train_Test_datasets → Train_Test_Network_dataset), downloaded 2026-10-28: **byte-identical** (same SHA-256), 211,043 records | official current release; some earlier papers report a 461,043-record version (300,000 normal), noted in the manuscript |
| Edge-IIoTset (Ferrag et al.) | `ML-EdgeIIoT-dataset.csv` (selected ML subset) | 157,800 | 157,800 | matches |

SHA-256 of the raw files used:
```
26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974  toniots/train_test_network.csv
53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a  Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv
30364eb529b71633f51f32941494de77edbb293459227cf6b7113b1234fc26ae  bot_iot_full/*.csv (hash of the 74 per-file sha256 lines)
```
Cleaned arrays: `manifests/manifest_meta.json` (dataset_hashes); checked by `tests/test_dataset_determinism.py`.
Labels: binary (benign/attack) from `attack` (Bot-IoT), `label` (TON-IoT), `Attack_label` (Edge-IIoTset).
Removed columns are listed in `data_prep/prepare_clean.py` (identifiers, ports, timestamps, payload/URI columns flagged
by the Edge-IIoTset authors, and the multiclass label columns).

Download source verified on 2026-10-28: the file in the dataset authors' shared folder
"TON_IoT datasets / Train_Test_datasets / Train_Test_Network_dataset" (OneDrive owner: Nour Moustafa) has the same
SHA-256 as the file used. No URL is given here because the folder link was not recorded; the hash identifies the file.
