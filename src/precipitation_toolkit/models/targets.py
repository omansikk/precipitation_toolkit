"""Exact-key, model-agnostic scoring and statistical primitives."""
from dataclasses import dataclass
from math import erf, exp, isfinite, log, pi, sqrt
from statistics import mean
from typing import Mapping

from .core import Channel, Key, Result, Status


@dataclass(frozen=True)
class Observation:
    key: Key
    channel: Channel
    value: float | None
    status: Status = Status.OK
    loq: float | None = None
    dependence_group: str = ""
    batch: str = ""
    time_uncertainty_s: float | None = None


@dataclass(frozen=True)
class Target:
    status: Status
    value: float | None
    reason: str = ""
    issues: tuple[tuple[Key, Status, str], ...] = ()


@dataclass(frozen=True)
class Residuals:
    values: Mapping[Key, float]
    status: Status
    reason: str = ""
    issues: tuple[tuple[Key, Status, str], ...] = ()


def residuals(expected, results, observations):
    expected, observations, results = tuple(expected), tuple(observations), tuple(results)
    prediction = {p.key: p for r in results for p in r.readings}
    observed = {o.key: o for o in observations}
    if (len(prediction) != sum(len(r.readings) for r in results)
            or len(observed) != len(observations) or len(set(expected)) != len(expected)
            or len({r.run_id for r in results}) != len(results)):
        return Residuals({}, Status.DUPLICATE, "Duplicate keys or run results")

    if (not expected or (set(prediction) | set(observed)) - set(expected)
            or any(p.key.event.run_id != r.run_id for r in results for p in r.readings)):
        return Residuals({}, Status.INVALID, "Empty or unexpected keys, or inconsistent run identity")

    failures = {r.run_id: (r.status, r.reason) for r in results if r.status != Status.OK}
    seen_groups = set()
    seen_measurements = set()
    values, issues = {}, []
    for key in expected:
        p, o = prediction.get(key), observed.get(key)
        measurement = (key.event, key.instrument)
        if key.event.run_id in failures:
            status, reason = failures[key.event.run_id]

        elif p is None or o is None:
            status, reason = Status.MISSING, "Missing prediction or measurement"

        elif o.status == Status.CENSORED or o.loq is not None or o.time_uncertainty_s is not None:
            status, reason = Status.UNSUPPORTED, "Censoring, LOQ or uncertain-time policy unavailable"

        elif measurement in seen_measurements or (o.dependence_group and o.dependence_group in seen_groups):
            status, reason = Status.UNSUPPORTED, "Repeated instrument summaries or declared dependence"

        elif (p.channel.name, p.channel.unit, p.channel.basis) != (o.channel.name, o.channel.unit, o.channel.basis):
            status, reason = Status.UNIT, "Channel unit or basis mismatch"

        elif p.status != Status.OK or o.status != Status.OK:
            status = p.status if p.status != Status.OK else o.status
            reason = p.reason or "Prediction or observation ineligible for log residual"

        elif any(v is None or not isfinite(v) or v <= 0 for v in (p.value, o.value)):
            status, reason = Status.INVALID, "Log residual requires positive finite values"

        else:
            values[key] = log(p.value) - log(o.value)
            seen_measurements.add(measurement)
            if o.dependence_group:
                seen_groups.add(o.dependence_group)

            continue

        issues.append((key, status, reason))

    return Residuals(values, issues[0][1] if issues else Status.OK,
                     issues[0][2] if issues else "", tuple(issues))


def gaussian(res, sigma):
    if res.status != Status.OK:
        return Target(res.status, None, res.reason, res.issues)

    if not isfinite(sigma) or sigma <= 0:
        return Target(Status.INVALID, None, "Sigma must be positive finite")

    baseline = -log(sigma) - .5*log(2*pi)
    terms = [x/sigma for x in res.values.values()]
    value = sum(baseline - (.5*x)*x for x in terms)
    if not isfinite(value):
        return Target(Status.NUMERICAL, None, "Log likelihood exceeds finite floating-point range")

    return Target(Status.OK, value)


def balanced(res):
    """Frozen five hourly draws plus End, one measurement channel per score."""
    if res.status != Status.OK:
        return Target(res.status, None, res.reason, res.issues)

    if len({k.channel for k in res.values}) != 1:
        return Target(Status.INVALID, None, "Score one channel at a time")

    runs = {}
    for key, value in res.values.items():
        event = key.event
        runs.setdefault(event.run_id, []).append((event.sample, event.phase, value))

    expected = {(str(i), "pre_sample") for i in range(1, 6)} | {("End", "end")}
    if not runs or any(len(rows) != 6 or {(s,p) for s,p,_ in rows} != expected for rows in runs.values()):
        return Target(Status.INVALID, None, "Require five prewithdrawals and exact End per run")

    hourly = mean(mean(v*v for _,p,v in rows if p == "pre_sample") for rows in runs.values())
    end = mean(next(v*v for _,p,v in rows if p == "end") for rows in runs.values())
    return Target(Status.OK, sqrt((hourly + end)/2))


def normal(value, center, width):
    return -.5*((value-center)/width)**2 - log(width) - .5*log(2*pi)


def truncated_normal(value, low, high, width, center=0.):
    if not isfinite(value):
        return Target(Status.INVALID, None, "Nonfinite coordinate")

    if not low <= value <= high:
        return Target(Status.SUPPORT, -float("inf"), "Coordinate outside closed support")

    mass = .5*(erf((high-center)/(sqrt(2)*width))-erf((low-center)/(sqrt(2)*width)))
    return Target(Status.OK, normal(value, center, width) - log(mass))
