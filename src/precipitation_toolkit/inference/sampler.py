"""Random-walk Metropolis with a fixed Gaussian proposal."""

import numpy as np


def metropolis(target, start, proposal, steps, rng):
    """Fixed symmetric Gaussian proposal. ForwardFailure propagates to caller."""
    current = np.asarray(start, dtype=float)
    value = target(current)
    if not np.isfinite(value):
        raise ValueError("Chain must start at a finite log density")

    accepted, chain = 0, []
    for _ in range(steps):
        candidate = current + proposal @ rng.standard_normal(len(current))
        candidate_value = target(candidate)
        if np.log(rng.uniform()) < candidate_value-value:
            current, value = candidate, candidate_value
            accepted += 1

        chain.append(current)

    return np.asarray(chain), accepted/steps
