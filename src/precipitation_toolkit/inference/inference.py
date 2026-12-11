"""Model-independent likelihood optimization, prior coordinates and profiling."""
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm, truncnorm

from precipitation_toolkit.models.core import Status
from precipitation_toolkit.models.targets import Target


def truncated(value, low, high, width, center=0.):
    return float(truncnorm.logpdf(value, (low-center)/width, (high-center)/width,
                                 loc=center, scale=width))


def delta_prior(beta_g, beta_b, width):
    if not 0 <= beta_g <= .75 or not 0 <= beta_b <= .75:
        return -np.inf

    return truncated(beta_b-beta_g, -beta_g, .75-beta_g, width)


@dataclass(frozen=True)
class Coordinate:
    name: str
    low: float
    high: float
    scale: float = 1.
    transform: str = "identity"
    prior_measure: str = "coordinate"

    def __post_init__(self):
        if not (self.name and self.low < self.high and isfinite(self.scale) and self.scale > 0
                and self.transform in ("identity", "exp")
                and self.prior_measure in ("coordinate", "physical")):
            raise ValueError("Invalid coordinate declaration")


class Problem:
    def __init__(self, coordinates, likelihood, prior):
        self.coordinates, self.likelihood, self.prior = tuple(coordinates), likelihood, prior
        self.names = tuple(c.name for c in self.coordinates)
        if not self.names or len(set(self.names)) != len(self.names) or not callable(prior):
            raise ValueError("Require unique coordinates and an explicit prior")

        self.bounds = [(c.low, c.high) for c in self.coordinates]
        self.scales = np.array([c.scale for c in self.coordinates])
        self.failures, self.calls, self.outside = [], 0, 0

    def parameters(self, x, *, prior=False):
        return {c.name: float(np.exp(v) if c.transform == "exp" and (
            not prior or c.prior_measure == "physical") else v)
                for c, v in zip(self.coordinates, x, strict=True)}

    def evaluate(self, x, *, posterior=False):
        self.calls += 1
        x = tuple(map(float, x))
        if len(x) != len(self.names) or not np.isfinite(x).all():
            result = Target(Status.INVALID, None, "Nonfinite or wrong coordinate vector")

        elif any(not lo <= v <= hi for v, (lo, hi) in zip(x, self.bounds, strict=True)):
            result = Target(Status.SUPPORT, -np.inf, "Outside coordinate bounds")

        else:
            try:
                lp = 0.
                if posterior:
                    lp = self.prior(self.parameters(x, prior=True))
                    lp += sum(v for c, v in zip(self.coordinates, x, strict=True)
                              if c.transform == "exp" and c.prior_measure == "physical")

                if np.isneginf(lp):
                    result = Target(Status.SUPPORT, -np.inf, "Outside declared prior support")

                elif not isfinite(lp):
                    result = Target(Status.NUMERICAL, None, "Nonfinite prior density")

                else:
                    likelihood = self.likelihood(self.parameters(x))
                    if likelihood.status != Status.OK:
                        result = likelihood

                    elif isfinite(likelihood.value + lp):
                        result = Target(Status.OK, float(likelihood.value + lp))

                    else:
                        result = Target(Status.NUMERICAL, None, "Nonfinite target")

            except (ArithmeticError, ValueError, KeyError) as exc:
                result = Target(Status.NUMERICAL, None, str(exc))

        if result.status == Status.SUPPORT:
            self.outside += 1

        elif result.status != Status.OK:
            self.failures.append(dict(x=x, status=result.status.value, reason=result.reason,
                                      issues=[dict(event=k.event.archived if k else None,
                                                   channel=k.channel if k else None,
                                                   instrument=k.instrument if k else None,
                                                   replicate=k.replicate if k else None,
                                                   status=s.value, reason=r)
                                              for k, s, r in result.issues]))

        return result


class EvaluationStopped(RuntimeError):
    pass


def optimize(problem, starts, *, posterior=False, fixed=None, max_evaluations=150):
    """Run bounded scalar or Powell solves and disclose limits and failures."""
    fixed = fixed or {}
    if max_evaluations < 3:
        raise ValueError("At least three evaluations are required")

    if set(fixed) - set(problem.names):
        raise ValueError("Unknown fixed coordinate")

    indices = [i for i, name in enumerate(problem.names) if name not in fixed]
    scales = problem.scales[indices]
    bounds = [(problem.bounds[i][0]/s, problem.bounds[i][1]/s)
              for i, s in zip(indices, scales, strict=True)]
    runs = []
    for initial in starts:
        x = np.array(initial, dtype=float)
        if x.shape != (len(problem.names),):
            raise ValueError("Invalid starting vector")

        for name, value in fixed.items():
            x[problem.names.index(name)] = value

        initial = x.tolist()
        best_x, best_value = None, None
        before = problem.calls

        def loss(y):
            nonlocal best_value, best_x
            x[indices] = y*scales
            target = problem.evaluate(x, posterior=posterior)
            if target.status != Status.OK:
                raise EvaluationStopped(f"{target.status.value}: {target.reason}")

            if best_value is None or target.value > best_value:
                best_x, best_value = x.copy(), target.value

            return -target.value

        try:
            loss(x[indices]/scales)
            if len(indices) == 1 and np.isfinite(bounds[0]).all():
                fit = minimize_scalar(lambda y: loss([y]), method="bounded", bounds=bounds[0],
                                      options={"maxiter": max_evaluations-1, "xatol": 1e-5})
                success, message = bool(fit.success), str(fit.message)

            elif indices:
                fit = minimize(loss, x[indices]/scales, method="Powell", bounds=bounds,
                               options={"maxfev": max_evaluations-1, "xtol": 1e-5, "ftol": 1e-8})
                success, message = bool(fit.success), str(fit.message)

            else:
                success, message = True, "All coordinates fixed"

        except EvaluationStopped as exc:
            success, message = False, str(exc)

        active = [] if best_x is None else [
            name for name, v, (lo, hi) in zip(problem.names, best_x, problem.bounds, strict=True)
            if (isfinite(lo) and abs(v-lo) <= 1e-5) or (isfinite(hi) and abs(v-hi) <= 1e-5)]
        runs.append(dict(start=initial, x=None if best_x is None else best_x.tolist(),
                         score=best_value, success=success, message=message, bounds_active=active,
                         evaluations=problem.calls-before))

    return runs


def profile(problem, name, grid, starts, *, max_evaluations=150):
    return [dict(fixed={name: x}, starts=optimize(problem, starts, fixed={name: x},
                                                max_evaluations=max_evaluations)) for x in grid]
