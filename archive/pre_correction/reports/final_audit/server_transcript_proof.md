# Proposition and proof for the complete server transcript

**Public / fixed (not protected).** The dataset-construction protocol and its output outside D_k (other clients'
datasets D_j, j ≠ k; the public pool C); preprocessing parameters fitted on C; client identifiers; declared sizes
m_1..m_K; hyperparameters (σ, C, δ, B, E, T, learning rate, weight decay, μ); the selection schedule S_1..S_T;
the public initialization θ_0 = f(C, seed).

**Protected.** The records of one client dataset D_k. Adjacency: D_k ≃ D_k' if one is D_k plus one record.

**Transcript.** T = (S_1..S_T; for every round t and k ∈ S_t the returned local model; the broadcast global models;
the final model). No other quantity derived from client data is sent: aggregation weights are m_k, and per-step
counts, losses and per-client ε are not transmitted.

**Proposition.** Under the setting above, T is (ε_k, δ)-DP with respect to D_k ≃ D_k', where ε_k is the RDP-to-DP
conversion of s_k composed Poisson-subsampled Gaussian mechanisms with rate q_k = 1/⌈m_k/B⌉, noise multiplier σ and
ℓ₂-sensitivity C, s_k = |{t: k ∈ S_t}|·E·int(1/q_k), and δ = 10⁻⁵. A record belongs to exactly one client, so the
record-level guarantee for the federation is max_k ε_k.

**Proof sketch.**
1. *Client k's steps.* Each executed step of client k computes Σ_{i∈B} clip_C(∇ℓ(w; z_i)) + N(0, σ²C²I) on a
   Poisson sample B of D_k with rate q_k, including when B is empty. Under add/remove, the clipped sum has
   sensitivity C, so the step is the Poisson-subsampled Gaussian mechanism; its RDP is bounded as implemented in
   Opacus (Mironov, Talwar & Zhang 2019).
2. *Adaptivity.* The input weights w of each step are a function of T's prefix (earlier outputs of client k, outputs
   of other clients, public quantities). RDP composes under adaptive selection of mechanisms (Mironov 2017), so the
   s_k steps of client k compose to Σ RDP.
3. *Other clients depend on D_k only through the transcript.* Client j ≠ k computes from D_j (fixed), its own
   randomness (independent of D_k's mechanism randomness), and the global model it receives, which is a prefix of
   T. Its updates are therefore randomized functions of the transcript so far and of quantities independent of D_k:
   they are adaptively chosen post-processing and do not add privacy loss for D_k. They do change when D_k
   changes, but only through T, which the composition already covers.
4. *Server computations.* FedAvg with weights m_j/Σm_j and broadcast are deterministic functions of the received
   models and public sizes. Adam, scaling by int(m_k q_k), weight decay and the proximal pull act on noisy
   gradients, current weights and public quantities only.
5. *Conversion.* RDP → (ε, δ) by the conversion used in Opacus (Balle et al. 2020); the PRV accountant (Gopi, Lee
   & Wutschitz 2021) gives an independent upper bound (eps_upper, eps_error = 0.01).
6. *Calibration.* σ is chosen from public quantities only, so the choice leaks nothing about D_k.

**Not covered.** Raw records before benchmark construction (encoding, deduplication, ambiguous-row removal, class
balancing, train/test split, client partition, source-machine choice, the value m_k); the unlabeled pools U_k of
setup A (conditional guarantee only); the original public-data runs with private-fitted preprocessing; floating-
point attacks on the noise sampler (secure_mode off); a malicious server; colluding clients.
