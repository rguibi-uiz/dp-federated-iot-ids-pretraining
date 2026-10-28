# Privacy verdict: VALIDATED UNDER EXPLICIT RESTRICTIONS

- **Protected unit:** one record of one client's private dataset in the cleaned benchmark.
- **Adjacency:** add/remove one record; mechanism parameters fixed by public declared sizes (no size assumption on
  the actual data).
- **Privacy domain:** client datasets of any size, given the public benchmark protocol, public pool, public
  preprocessing, declared sizes, hyperparameters and data-independent schedule.
- **ε, δ:** ε_worst ∈ {3, 8} (RDP upper bound, calibrated ≤ target; max excess −3·10⁻¹³) and the corresponding PRV
  upper bound (2.75 / about 7.3); δ = 10⁻⁵. Setup A: ε ≈ 22–26 (σ = 1), conditional on U_k.
- **Accounting:** per-client persistent RDP and PRV accountants over executed steps; 15,900 client budgets
  recomputed independently with zero difference (`accountant_reconciliation.csv`).
- **Server observations:** schedule, every returned local model, every broadcast, the final model.
- **Implementation match:** verified by code reading of Opacus 1.5.4 and by tests (mechanism parameters identical
  for neighbours; empty batches noised; preprocessing isolation; stored budgets reproducible). Tests check the
  implementation; the privacy statement itself rests on the cited analyses.
- **Restrictions:** benchmark construction and m_k are outside the guarantee; setup A is conditional; secure noise
  generation off; honest-but-curious server, no collusion.
- **Residual risks:** raw-record DP not provided; no empirical privacy attack performed.
