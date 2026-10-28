# Adjacency analysis

**Problem in the October 28 proposition.** It used add/remove adjacency while "fixing the client sizes", and the
implementation derived q_k, the steps per epoch, the gradient scaling, σ and the FedAvg weights from len(D_k).
Adding or removing a record could change those parameters (and the server learns len(D_k) from the aggregation
weight), so neighbouring datasets did not run the same mechanism; "client sizes are public" contradicted the
adjacency relation.

**Options considered.**
- *A. Fixed slots with dummy records.* Not needed and not what the code does; a dummy record would contribute a
  gradient, so it is not equivalent to removal.
- *B. Replace-one, fixed size.* The code naturally fixes sizes, but the Opacus RDP bound is stated for add/remove;
  replace-one sensitivity is 2C and would require a separate accounting. Rejected: weaker and needs new accounting.
- *C. Variable size with data-independent parameters (chosen).* All mechanism parameters are functions of the
  public declared size m_k: q_k = 1/⌈m_k/B⌉, int(1/q_k) steps per epoch, scaling by int(m_k q_k), σ calibrated from
  {m_j} and the schedule, FedAvg weights m_k/Σm_j. The mechanism is then defined for a dataset of any size; for
  D_k and D_k' = D_k ∪ {x} it differs only in the data, and each step is exactly the Poisson-subsampled Gaussian
  mechanism with rate q_k and sensitivity C under add/remove adjacency, which is what the RDP and PRV accountants
  analyse. This is the standard DP-SGD setting with a fixed sampling rate.

**Implementation.** `fedcssl/train.py: public_size, sampling_rate, supervised(public_size=...)`, aggregation and
calibration (this branch). Verified: identical outputs on the benchmark (m_k = n_k); neighbouring datasets give
identical q, steps, scaling, σ and accounted ε (`tests/scientific_validation/test_privacy_mechanism.py`).

**What m_k means.** m_k is published metadata of the benchmark protocol (the labeled-set size assigned to client k).
It is not protected; the guarantee concerns which records the client holds, not how many the protocol declared.
