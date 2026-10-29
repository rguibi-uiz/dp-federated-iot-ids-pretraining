# Literature audit (2026-10-27)

## What was verified

- **Added in this audit (confirmed by web search):** Friha et al. 2023 (2DF-IDS, *Computers &
  Security* 127:103097); Chathoth, Jagannatha & Lee 2021 (arXiv:2101.09878); Bahri et al. 2022
  (SCARF, ICLR 2022 spotlight).
- **References added in the earlier drafting round** (Tramèr & Boneh 2021; De et al. 2022; Amid et
  al. 2022; McMahan et al. 2018; Mironov, Talwar & Zhang 2019; Gopi, Lee & Wutschitz 2021; Zhuang,
  Wen & Zhang 2022; Lubana et al. 2022; Shokri et al. 2017; Carlini et al. 2022; Arp et al. 2022;
  Engelen, Rimmer & Joosen 2021; Kapoor & Narayanan 2023; Holm 1979; Nosek et al. 2018): titles,
  authors and venues are well-established, but DOIs were **not** added or checked individually.
- **The six author papers:** metadata as supplied by the authors, with DOIs. The CRC chapter title
  differs between the old bibliography ("…: Federated and Split Learning") and the author-supplied
  list ("Scalable IoT anomaly detection"). **Needs author confirmation.**
- **The 58 references inherited from the earlier manuscript:** not re-verified one by one in this
  round. **Needs external verification** (DOIs, page numbers) before submission; MDPI asks for DOIs
  where available.

## Related-work positioning (verified entries only)

| Paper | Method | Privacy guarantee | Data | Pretraining | Public-only baseline | Leakage controls | Statistics | Main limitation for our question |
|---|---|---|---|---|---|---|---|---|
| Friha et al. 2023 (2DF-IDS) | Decentralized FL, DP gradient exchange | DP on shared gradients (as described by the authors) | Industrial IoT benchmarks | None | No | Not reported in the summary we checked | Not checked | No pretraining, no public-data control |
| Chathoth et al. 2021 | DP federated IDS, continual-learning-based DP training | DP-SGD with heterogeneous privacy cohorts | IoT IDS data | None | No | Not checked | Not checked | Preprint |
| Tramèr & Boneh 2021 | DP learning on handcrafted / pretrained features | Record-level DP | Images | Public features | Yes (linear models on features) | n/a | n/a | Not IDS, not federated |
| Bahri et al. 2022 (SCARF) | Contrastive learning by random feature corruption | None | OpenML tabular | Self-supervised | n/a | n/a | n/a | Not private, not federated |
| This study | FedAvg + DP-SGD; contrastive / masked-reconstruction / public supervised pretraining | Record-level DP over the cleaned benchmark; end-to-end for private clients with public pretraining (corrected pipeline) | Edge-IIoTset, TON-IoT, Bot-IoT | Unlabeled client pools; public pool | Yes | Deduplication before split, public-only preprocessing, source-IP pools | Pre-declared tests, Holm, 10–30 seeds | Binary task, random test split, benchmark-level construction not covered by DP |

## Gaps that remain

- A systematic search for DP federated IDS with self-supervised or public pretraining was not done;
  only the three entries above were verified in this round.
- Literature on privacy accounting under client subsampling at the server (user-level DP) is
  cited only through McMahan et al. 2018 and Geyer et al. 2017.
