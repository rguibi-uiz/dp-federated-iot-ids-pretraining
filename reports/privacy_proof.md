# Privacy proposition and proof sketch

## Setting

Fix the cleaned benchmark, the public pool C, the partition into client datasets D_1, …, D_K,
the client-selection schedule S_1, …, S_T (drawn before training, independently of the data),
the public initialization θ_0 (a function of C and a seed only), all hyperparameters, and, by
assumption, the client sizes n_k (hence q_k = 1/⌈n_k/B⌉, the number of local steps and the
calibrated σ). In the corrected public experiments (`preprocess="public"`), every feature
transform is a function of C only.

**Adjacency.** D_k ≃ D_k' if one is obtained from the other by adding or removing one record,
with q_k held fixed (the sampling rate is treated as a public parameter).

**Adversary and transcript.** An honest-but-curious server that observes, for every round t and
every k ∈ S_t, the local model returned by client k, and that knows C, θ_0, the schedule and all
hyperparameters. Clients do not collude with the server.

## Proposition

For each client k, the server's transcript is (ε_k, δ + δ_e)-differentially private with respect
to D_k ≃ D_k', where ε_k is the RDP-to-DP conversion (Balle et al., 2020) of the composed RDP of
s_k Poisson-subsampled Gaussian mechanisms (rate q_k, noise multiplier σ, sensitivity C under
add/remove), s_k = (number of rounds with k ∈ S_t) × E × ⌈n_k/B⌉, δ = 10^{-5}, and
δ_e < 10^{-15} accounts for the empty-batch event (privacy_audit.md §3). Because each record
belongs to exactly one client, the record-level guarantee for the federation is
max_k ε_k = ε_worst.

## Proof sketch

1. *One step.* At each local step client k Poisson-samples its batch with rate q_k, clips each
   per-sample gradient to norm ≤ C, sums, and adds N(0, σ²C²I). Under add/remove adjacency the sum
   has ℓ₂-sensitivity C, so the step is the Poisson-subsampled Gaussian mechanism, whose RDP is
   bounded by Mironov, Talwar and Zhang (2019), as implemented by Opacus' RDP accountant.
2. *Everything else in the step is post-processing.* Division by the expected batch size, the
   FedProx pull μ(w − w_global), Adam's moment updates and weight decay depend only on the noisy
   gradient, the current weights and public quantities.
3. *Adaptivity.* The weights at each step depend on earlier noisy outputs of client k and on the
   global model, which in turn depends on other clients' outputs (functions of D_j, j ≠ k, which do
   not change under D_k ≃ D_k') and on public quantities. RDP composes under adaptive choice of
   mechanisms (Mironov, 2017), so the s_k steps compose to the stated RDP.
4. *Transcript.* The returned local models, FedAvg averages and broadcasts are functions of the
   composed outputs, of quantities independent of D_k, and of public information, so they are
   post-processing.
5. *Conversion.* RDP → (ε, δ) by the conversion of Balle et al. (2020); the PRV accountant gives an
   independent numerical upper bound (Gopi, Lee and Wutschitz, 2021), with eps_error = 0.01.
6. *Empty batches.* The implementation deviates from the mechanism only when a Poisson batch is
   empty. That event has probability < 3·10^{-20} per step; a union bound adds δ_e < 10^{-15}.

## What is not covered

- Raw records before benchmark construction (encoding, deduplication, ambiguous-row removal,
  balancing, train/test split, source-IP pool selection, client partition).
- The unlabeled pools U_k in setup A (contrastive pretraining without DP): there the statement
  holds for L_k only, conditional on U_k (since U_k ∩ L_k = ∅).
- The original public runs (`outputs_public*`, legacy preprocessing): column selection and median
  imputation depended on private records, so the proposition does not apply to them.
- Changes of client sizes (q_k treated as public); floating-point attacks on the noise sampler
  (secure_mode off); malicious servers or colluding clients.
