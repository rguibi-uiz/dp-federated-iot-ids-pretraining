# Related-manuscript disclosure (editor-facing draft; freeze round, 2026-10-31)

**Basis:** `reports/final_privacy_audit/paper_a_b_overlap.md`, a read-only audit of Paper A. It found no reused runs, tables, figures, privacy proofs or text (≤ 0.6% overlap, all boilerplate: dataset names and affiliations). The verification in this round re-read that report and confirmed, in Paper B's code, the single shared data artifact: `prepare_clean.py: legacy_overlap` reads the earlier study's processed arrays to measure the 55.9% duplication. Paper A was not opened for writing.

**Fields the authors must complete before submission** (not invented here):
- [STATUS OF PAPER A]: not accepted at IEEE Access (decision letter not on disk). Whether it is currently under review anywhere (Computers & Security? JISA?) is **unknown**. A Future Internet revision exists as a workspace and has not, per its own files, been submitted.
- [MANUSCRIPT ID, if under review]: none known; do not fill unless real.

---

**Related manuscript.** The same authors previously prepared a manuscript titled "Fed-CSSL-DP: Federated Contrastive Self-Supervised Learning with Differentially Private Fine-Tuning for IoT Intrusion Detection under Non-IID Data". It proposed a federated contrastive pretraining method with DP-SGD fine-tuning and evaluated it on Bot-IoT, TON-IoT and Edge-IIoTset. That manuscript is not published; [STATUS OF PAPER A].

The present submission is a separate study with different research questions. It does not propose a method. It evaluates, under a leakage-controlled and pre-declared protocol, whether self-supervised pretraining (including that contrastive method, as one of two objectives) or supervised pretraining on public data improves differentially private federated intrusion detection. It also reports the privacy boundary of each setting, operational metrics at a simulated low attack rate, and an evaluation on unseen source hosts.

It shares the public datasets, the compact model architecture and the DP-SGD tooling with the earlier manuscript. One figure of its leakage audit, the train–test duplication rate under the original preprocessing, was measured on the earlier study's processed data, which the paper states. No text, figures, tables or experimental results are reused; every result comes from new runs.

The conclusions differ from those of the earlier manuscript. On the corrected data, self-supervised pretraining did not significantly improve AUC under DP in any pre-declared test. A contrastive warm-up improved F1 only at the default decision threshold. We can provide the earlier manuscript to the editor on request.

---

**Notes for the authors:**
- If Paper A is submitted to Future Internet or elsewhere, both submissions must disclose each other, and Paper A must not present Paper B's findings as its own. Paper A's own files already require this.
- Do not attach reviewer correspondence from the earlier submission to the public repository.
- Paper B refers to Paper A only as "an earlier, unpublished version of this study" (§4 contribution 1, Table 1 caption, §5.3). If Paper A is published, replace these mentions with a citation.

---

## Update 2026-11-03: author decision
The authors decided **not to submit Paper A**. It is therefore not under consideration at any journal, and no related-manuscript disclosure is required for Paper B.

If the submission form asks whether the manuscript or an earlier version was previously submitted elsewhere, answer **yes**, with:

> An earlier version of this study, with a different method focus and without the corrected evaluation protocol, was submitted to IEEE Access and was not accepted. The present manuscript is a substantially new study: it re-evaluates that method under a leakage-controlled, pre-declared protocol, adds public-data pretraining experiments, and reaches different conclusions. All results come from new runs.

If Paper A is ever submitted in the future, both manuscripts must disclose each other.
