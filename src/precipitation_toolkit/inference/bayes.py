"""Run an injected, existing Metropolis implementation with strict failure gates."""
from pathlib import Path
from time import perf_counter

import numpy as np

from precipitation_toolkit.models.core import Status
from .inference import EvaluationStopped


def diagnostics(samples, backend):
    x = np.asarray(samples)
    if (x.ndim != 2 or x.shape[0] < 4 or x.shape[1] < 20
            or not np.isfinite(x).all() or np.any(np.ptp(x, axis=1) == 0)):
        return dict(status="insufficient_or_stuck")

    rank, folded = (backend.ranks(backend.split(z)) for z in (x, abs(x-np.median(x))))
    ratios = [float(np.sqrt(v/w)) if w > 0 else None
              for w, v in (backend.variance(z) for z in (rank, folded))]
    q05, q95 = np.quantile(x, [.05, .95])
    bulk = backend.ess(rank)
    tail = min(backend.ess(backend.split(x <= q05)), backend.ess(backend.split(x >= q95)))
    mcse = float(x.std(ddof=1)/np.sqrt(backend.ess(backend.split(x))))
    return dict(status="ok" if all(r is not None and r <= 1.01 for r in ratios)
                and min(bulk, tail) >= 400 else "failed_gate", rhat_rank=ratios[0],
                rhat_folded=ratios[1], bulk=bulk, tail=tail, mcse_mean=mcse)


def sample(problem, starts, proposal, *, seed, warmup, draws, sampler, backend, destination):
    starts = np.asarray(starts, float)
    proposal = np.asarray(proposal, float)
    if (starts.shape != (4, len(problem.names)) or
            len(np.unique(starts, axis=0)) != len(starts) or
            proposal.shape != (len(problem.names), len(problem.names)) or
            not np.isfinite(proposal).all() or np.linalg.matrix_rank(proposal) != len(problem.names)
            or warmup < 0 or draws < 20):
        raise ValueError("Require four distinct starts, fixed nonsingular proposal and valid lengths")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    before = problem.calls
    chains, details = [], []
    for i, (start, child) in enumerate(zip(starts, np.random.SeedSequence(seed).spawn(4), strict=True)):
        rng = np.random.default_rng(child)
        def target(x):
            result = problem.evaluate(x, posterior=True)
            if result.status in (Status.OK, Status.SUPPORT):
                return result.value

            raise EvaluationStopped(f"{result.status.value}: {result.reason}")

        try:
            chain, acceptance = sampler(target, start, proposal, warmup+draws, rng)
            chains.append(chain[warmup:])
            np.savez_compressed(destination/f"chain_{i}.npz", chain=chain, warmup=warmup, start=start)
            details.append(dict(chain=i, status="complete", acceptance=acceptance, spawn_key=child.spawn_key))

        except (EvaluationStopped, ValueError) as exc:
            details.append(dict(chain=i, status="failed", reason=str(exc), spawn_key=child.spawn_key))

    diag = {}
    if len(chains) == 4:
        chains = np.stack(chains)
        diag = {name: diagnostics(chains[..., i], backend) for i, name in enumerate(problem.names)}

    passed = bool(diag) and all(v["status"] == "ok" for v in diag.values())
    return chains if passed else None, dict(
        status="passed_diagnostic_gates" if passed else "withheld", names=problem.names,
        seed=seed, starts=starts.tolist(), proposal=proposal.tolist(), warmup=warmup, draws=draws,
        elapsed_s=perf_counter()-t0, evaluations=problem.calls-before, diagnostics=diag, chains=details)


def predictive(likelihood, parameters, *, seed):
    rng = np.random.default_rng(seed)
    records, failures = [], []
    parameters = tuple(parameters)
    if not parameters:
        raise ValueError("Require a nonempty predictive draw set")

    for i, p in enumerate(parameters):
        status, values = likelihood.predict(p)
        if status.status != Status.OK:
            failures.append(dict(draw=i, status=status.status.value, reason=status.reason))
            continue

        try:
            draws = []
            for block, value in zip(likelihood.blocks, values, strict=True):
                y = block.simulate(value, p, rng)
                if not np.isfinite(y).all():
                    raise ValueError("Nonfinite predictive observation")

                if block.contrast is not None and not block.simplex(y):
                    failures.append(dict(draw=i, status="outside_simplex_approximation",
                                         observations=[o.id for o in block.rows], values=y.tolist()))

                draws.extend(dict(observation=o.id, event=o.key.event.archived, latent=mu,
                                  observed=float(v), censor=(
                                      o.censor if o.limit is not None and (
                                          (o.censor == "lower" and v <= o.limit)
                                          or (o.censor == "upper" and v >= o.limit)) else ""))
                             for o, mu, v in zip(block.rows, value, y, strict=True))

            records.append(dict(draw=i, values=draws))

        except (ValueError, KeyError, ArithmeticError) as exc:
            failures.append(dict(draw=i, status="numerical_failure", reason=str(exc)))

    return dict(status="incomplete_aggregate_withheld" if failures else "complete",
                requested=len(parameters), failures=failures, records=records)
