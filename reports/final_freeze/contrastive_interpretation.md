# Contrastive warm-up: final interpretation (freeze round, 2026-10-31)

**Verified artifacts:** `reports/confirmatory_decision.{md,json}`, regenerated in this round from the 180 correction-v2 runs (`outputs/*/lf0.05/{fedavg_dp_s1,fed_cssl_dp_w5_s1}/seed_100–129.json`), and Table 6 (`paper/tables/tab_confirm.tex`).

| Dataset | ΔF1 (Holm p) | ΔAUC (Holm p) | Recall | FPR | ΔPR-AUC (descriptive) |
|---|---|---|---|---|---|
| Edge-IIoTset | +0.012 (0.453) | −0.023 (0.001) | 0.64 → 0.65 | 0.44 → 0.44 | −0.022 |
| TON-IoT | +0.070 (<0.001) | +0.008 (0.104) | 0.73 → 0.80 | 0.18 → 0.13 | −0.013 |
| Bot-IoT | +0.162 (<0.001) | −0.002 (0.586) | 0.71 → 0.84 | 0.19 → 0.11 | −0.004 |

**Plan:** unchanged (seeds 100–129, F1 primary, AUC safeguard "no significant loss", Holm over 3, ≥ 2 of 3). **Verdict: CONFIRMED.**

**Distinctions now kept apart in the text:**
- Fixed-threshold F1: improved on TON-IoT and Bot-IoT (pre-declared, significant).
- Recall and FPR: improved (descriptive, no tests).
- ROC-AUC and PR-AUC: no demonstrated improvement. No claim is made that the rankings are identical.
- Calibration: not measured.
- Non-inferiority: not tested. The safeguard is explicitly described as a failure to detect a significant loss.

**Wording changed** (overly categorical → evidence-matched):
1. Abstract: "but not AUC" → "without a demonstrated AUC gain".
2. Contribution 4: "moves the operating point rather than improving discrimination" → "a fixed-threshold gain without a demonstrated gain in ranking metrics (AUC, PR-AUC)".
3. §6.2: "did not rank attacks … better …; … a better point of a similar ROC curve" → "the experiments do not show that the warm-up ranks attacks … better …; its demonstrated benefit is a better, and more reliable, fixed-threshold operating point".
4. §9.1: "without improving AUC on any dataset" → "without a significant AUC gain on any dataset".
5. Conclusions: "but it did not improve discrimination" → "but no corresponding gain in AUC or PR-AUC was demonstrated".

**Preserved:** the threshold-calibration limitation ("whether calibrating the threshold of FedAvg+DP on validation data would give the same benefit was not tested"). No calibration experiment was run.
