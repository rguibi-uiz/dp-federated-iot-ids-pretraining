"""
Persistent per-client DP accounting for federated learning.

Rationale (bug this module fixes):
    The previous scripts instantiated `opacus.PrivacyEngine()` inside every
    (round, client) local training call. Each PrivacyEngine creates its own
    fresh accountant, so the ε value returned by `pe.get_epsilon()` reflected
    only the privacy loss of ONE local epoch on ONE client — not the
    cumulative privacy loss of that client across all rounds of federation.

    The correct analysis under DP-SGD composition requires one persistent
    accountant per client, stepped on every private gradient step that
    client performs for the entire federation.

Usage pattern in a federated training script:

    from src.dp_accounting import (
        init_client_accountants,
        attach_dp,
        step_client_accountant,
        summarize_client_epsilons,
    )

    # BEFORE the round loop, build one accountant per client (use their
    # actual local dataset sizes, which determine the Poisson sample rate):
    client_sizes = {cid: len(load_client_y(cid)) for cid in range(num_clients)}
    accountants, sample_rates = init_client_accountants(client_sizes, BATCH_SIZE)

    # Inside each client's local DP-SGD training, wrap the optimizer with
    # opacus (for the clipping + noise mechanism), then after each
    # optimizer.step() step the PERSISTENT accountant for that client:
    model, optimizer, loader = attach_dp(
        model, optimizer, loader,
        noise_multiplier=NOISE_MULTIPLIER, max_grad_norm=MAX_GRAD_NORM,
    )
    for xb, yb in loader:
        ...
        optimizer.step()
        step_client_accountant(
            accountants[cid],
            noise_multiplier=NOISE_MULTIPLIER,
            sample_rate=sample_rates[cid],
        )

    # AFTER all rounds are done (or at any checkpoint you release), compute
    # the cumulative ε per client and the worst-case headline ε:
    eps_summary = summarize_client_epsilons(accountants, delta=DELTA)
    # eps_summary contains: epsilon_per_client, epsilon_worst, epsilon_mean,
    # delta, accountant.

Important: release the model from a FIXED round (e.g. the last round),
not the best-F1 round. Best-F1 selection is a data-dependent release and is
NOT covered by the DP-SGD analysis. Doing so leaks additional information
about the private data and invalidates the ε guarantee.
"""
from typing import Dict, Tuple, Any, Mapping

from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant


def init_client_accountants(
    client_sizes: Mapping[int, int],
    batch_size: int,
) -> Tuple[Dict[int, RDPAccountant], Dict[int, float]]:
    """Create one persistent RDPAccountant per client.

    Args:
        client_sizes: mapping {client_id: num_local_samples}. Clients with
            0 samples are skipped.
        batch_size: the physical batch size used by DataLoader. Opacus'
            `make_private` uses Poisson subsampling with
            sample_rate = 1 / len(loader) = batch_size / n_samples.

    Returns:
        (accountants, sample_rates) — two dicts keyed by client_id.
    """
    accountants: Dict[int, RDPAccountant] = {}
    sample_rates: Dict[int, float] = {}
    for cid, n in client_sizes.items():
        if n <= 0:
            continue
        accountants[cid] = RDPAccountant()
        sample_rates[cid] = float(batch_size) / float(n)
    return accountants, sample_rates


def attach_dp(
    model,
    optimizer,
    data_loader,
    noise_multiplier: float,
    max_grad_norm: float,
):
    """Thin wrapper around `PrivacyEngine.make_private`.

    We still use Opacus for the per-sample clipping + Gaussian noise
    mechanism, but we DO NOT use the PrivacyEngine's internal accountant
    for reporting — the caller is expected to maintain its own persistent
    accountant and step it manually via `step_client_accountant`.
    """
    pe = PrivacyEngine()
    return pe.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )


def step_client_accountant(
    accountant: RDPAccountant,
    noise_multiplier: float,
    sample_rate: float,
) -> None:
    """Record one DP-SGD step in the persistent RDPAccountant."""
    accountant.step(
        noise_multiplier=noise_multiplier,
        sample_rate=sample_rate,
    )


def summarize_client_epsilons(
    accountants: Mapping[int, RDPAccountant],
    delta: float,
) -> Dict[str, Any]:
    """Compute per-client cumulative ε and the worst-case headline ε.

    Returns a dict that can be merged directly into a results JSON:
        {
            "epsilon_per_client": {"0": 3.2, "1": 6.4, ...},
            "epsilon_worst":      23.88,
            "epsilon_mean":       8.34,
            "delta":              1e-5,
            "accountant":         "RDP",
        }

    The worst-case ε IS the formal sample-level DP guarantee (the contract
    the paper can advertise). The mean is descriptive only.
    """
    per_client: Dict[str, Any] = {}
    for cid, acc in accountants.items():
        try:
            per_client[str(cid)] = float(acc.get_epsilon(delta=delta))
        except Exception:
            per_client[str(cid)] = None

    valid = [e for e in per_client.values() if e is not None]
    worst = float(max(valid)) if valid else None
    mean = float(sum(valid) / len(valid)) if valid else None

    return {
        "epsilon_per_client": per_client,
        "epsilon_worst": worst,
        "epsilon_mean": mean,
        "delta": float(delta),
        "accountant": "RDP",
    }
