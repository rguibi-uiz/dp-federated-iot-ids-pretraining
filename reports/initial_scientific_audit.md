# Initial scientific audit (start of 2026-10-27 audit; highest risks first)

1. **Privacy claim vs implementation (critical).** The "end-to-end DP" public-data experiments used
   column selection and median imputation fitted on the full training split, i.e. on private records.
2. **Statistical presentation.** The 14-test public family contained 2 TON-IoT source-IP comparisons
   not shown in Table 6; the abstract said tests were fixed "before each experiment" although the first
   grid was not pre-declared; "exact" privacy accounting overclaimed numerical upper bounds.
3. **Dataset provenance.** The TON-IoT file (211,043 records) differs from the 461,043 records reported in some
   papers. Resolved on 2026-10-28: the file currently in the authors' official folder is byte-identical to ours.
4. **Generality of the negative result.** Only one self-supervised objective was tested.
5. **Operational relevance.** Only AUC/F1 on balanced test sets; no low-prevalence or FPR-constrained metrics.
6. **Untested claims.** "Compact model for gateways" without measured costs; no sensitivity to α.
7. **Benchmark-level construction** (encoding, deduplication, balancing, partition, source-IP choice)
   uses all records; the guarantee must be stated over the cleaned benchmark.
8. **Test-suite gap.** No automated checks of the privacy boundary, accounting or data isolation.
