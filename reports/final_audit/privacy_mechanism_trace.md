# Privacy mechanism trace (branch final-scientific-corrections)

Versions: torch 2.10.0, opacus 1.5.4 (source read in the installed package).

| Step | Code | Depends on private data? |
|---|---|---|
| Client partition, public pool | `fedcssl/public.py: split_public_private, build_public_private` | benchmark construction (outside the guarantee) |
| Declared size m_k | `"m": len(idx)` at partition time; `fedcssl/train.py: public_size()` | public metadata of the benchmark |
| Selection schedule | `run_federated`: `random.sample` for all rounds, drawn before training (Python RNG, seeded) | no |
| σ calibration | `calibrate_sigma(clients, schedule, target)` uses m_k and the schedule only | no |
| Sampling | `DPDataLoader(dataset, sample_rate=q_k)`, q_k = 1/⌈m_k/64⌉; Opacus `UniformWithReplacementSampler`: each record independently with prob. q_k, **int(1/q_k)** batches per epoch | rate and step count: no; batch content: yes |
| Per-sample gradients, clipping | Opacus `GradSampleModule`, `DPOptimizer.clip_and_accumulate`, flat clipping C = 1 | yes (bounded) |
| Noise | `DPOptimizer.add_noise`: N(0, σ²C²) per coordinate added to the clipped sum; `secure_mode=False` | no |
| Scaling | `scale_grad`: divide by `expected_batch_size = int(m_k·q_k)` (set from m_k) | no |
| Empty batch | forward on the empty batch, `out.sum().backward()` → zero per-sample gradients → clip, noise, step as usual | no deviation |
| Optimizer | Adam (fresh per local pass), weight decay 1e-5, optional proximal pull on the noisy gradient | post-processing |
| Accounting | one RDPAccountant and one PRVAccountant per client for the whole run, stepped once per executed noisy step with (σ, q_k) | — |
| Aggregation | `average(states, sizes)` with sizes = m_k of the selected clients | no |
| Release | final round (30); per-round test evaluation logged only | no |

Before this branch, q_k, the step count and `expected_batch_size` were derived by Opacus from len(D_k), σ calibration
and FedAvg weights used len(D_k), and an empty batch skipped the backward pass (which would have raised an error;
no empty batch occurred). On the benchmark m_k = len(D_k), so the corrected code reproduces every stored run
bit-exactly (`reports/reproduction_check.json`).

Executed steps per client: s_k = (rounds in which k is selected) × E × int(1/q_k). For 98 of 15,900 client-runs
int(1/q_k) = ⌈m_k/64⌉ − 1 because 1/q_k evaluates to 104.99999999999999; the accountant counts executed steps,
and σ calibration assumed ⌈m_k/64⌉ steps, so those clients' ε lies slightly below the calibration target.
