"""Fixed observation eligibility and explicitly declared Gaussian blocks."""
from dataclasses import dataclass
from math import isfinite, log, pi

import numpy as np
from scipy.linalg import cholesky, helmert, solve_triangular
from scipy.special import log_ndtr

from precipitation_toolkit.models.core import Channel, Key, Request, Status
from precipitation_toolkit.models.targets import Target


@dataclass(frozen=True)
class Observation:
    id: str
    key: Key
    channel: Channel
    value: float | None
    batch: str
    sample_group: str
    source: str
    status: Status = Status.OK
    censor: str = ""
    limit: float | None = None

    def __post_init__(self):
        if not all((self.id, self.batch, self.sample_group, self.source,
                    self.channel.unit, self.channel.basis)) or self.channel.name != self.key.channel:
            raise ValueError("Observation identity, channel, grouping and provenance required")

        if self.status == Status.CENSORED:
            if self.censor not in ("lower", "upper") or self.value is not None or (
                    self.limit is None or not isfinite(self.limit)):
                raise ValueError("Declare the direction and finite limit of the censoring event")

        elif self.censor or self.limit is not None:
            raise ValueError("Censor metadata requires censored status")

        elif self.status in (Status.OK, Status.ZERO):
            if self.value is None or not isfinite(self.value) or (
                    (self.value == 0) != (self.status == Status.ZERO)):
                raise ValueError("Report a finite value with its appropriate zero status")

        elif self.status not in (Status.MISSING, Status.UNDEFINED) or self.value is not None:
            raise ValueError("Invalid observation status or value")


class Gaussian:
    def __init__(self, rows, covariance, *, measure, covariance_basis,
                 log_scale=None, edges=None, weighting=None):
        self.rows = tuple(rows)
        if not self.rows or not covariance_basis:
            raise ValueError("Require rows and an explicit covariance basis")

        if measure not in ("physical", "log", "lognormal", "contrast"):
            raise ValueError("Unsupported measurement coordinate")

        self.measure, self.log_scale, self.covariance_basis = measure, log_scale, covariance_basis
        self.contrast = None
        self.edges, self.weighting = edges, weighting
        if measure == "contrast":
            if (edges is None or len(edges) != len(self.rows) + 1 or len(self.rows) < 2
                    or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)
                    or weighting not in ("number", "volume")
                    or len({(o.key.event, o.sample_group) for o in self.rows}) != 1
                    or any(o.channel.unit != "1" or o.channel.basis != f"{weighting} bin fraction"
                           or o.key.channel != f"bin_{i}" for i, o in enumerate(self.rows))):
                raise ValueError("Require ordered fraction bins, fixed edges and one PSD sample")

            self.edges = tuple(edges)
            self.contrast = helmert(len(self.rows))

        elif edges is not None or weighting is not None:
            raise ValueError("PSD metadata requires contrast measure")

        dimension = len(self.rows) - (self.contrast is not None)
        cov = np.asarray(covariance, dtype=float)
        if (cov.shape != (dimension, dimension) or not np.isfinite(cov).all()
                or not np.allclose(cov, cov.T, atol=0., rtol=1e-12)):
            raise ValueError("Covariance must be finite and symmetric in the declared coordinate")

        self.covariance = cov.copy()
        try:
            self.factor = cholesky(cov, lower=True)

        except np.linalg.LinAlgError as exc:
            raise ValueError("Covariance must be positive definite in its declared coordinates") from exc

        self.censored = any(o.status == Status.CENSORED for o in self.rows)
        if self.censored and (self.contrast is not None or np.any(cov != np.diag(np.diag(cov)))):
            raise ValueError("Censored correlated blocks are unsupported")

        if any(o.status not in (Status.OK, Status.ZERO, Status.CENSORED) for o in self.rows):
            raise ValueError("Only predeclared eligible measurements belong in a likelihood block")

        if measure in ("log", "lognormal") and any(
                (o.limit if o.status == Status.CENSORED else o.value) <= 0 for o in self.rows):
            raise ValueError("Log measurements and log censoring limits must be positive")

        if self.contrast is not None and not self.simplex([o.value for o in self.rows]):
            raise ValueError("Observed fractions must sum to one on the declared bins")

    @staticmethod
    def simplex(values):
        return min(values) >= 0 and abs(sum(values)-1) <= 1e-10

    def coordinates(self, values):
        values = np.asarray(values, dtype=float)
        if self.contrast is not None:
            if not self.simplex(values):
                raise ValueError("Predicted fractions outside the declared simplex")

            return self.contrast @ values

        if self.measure in ("log", "lognormal"):
            if np.any(values <= 0):
                raise ValueError("Log prediction undefined at nonpositive values")

            return np.log(values)

        return values

    def factor_at(self, parameters):
        return self.factor if self.log_scale is None else self.factor * np.exp(parameters[self.log_scale])

    def density(self, values, parameters):
        mu = self.coordinates(values)
        factor = self.factor_at(parameters)
        if self.censored:
            answer = 0.
            for o, center, sd in zip(self.rows, mu, factor.diagonal(), strict=True):
                value = o.limit if o.status == Status.CENSORED else o.value
                transformed = log(value) if self.measure in ("log", "lognormal") else value
                z = (transformed-center)/sd
                if o.status == Status.CENSORED:
                    answer += log_ndtr(z if o.censor == "lower" else -z)

                else:
                    answer += -.5*(z*z + log(2*pi))-log(sd)
                    if self.measure == "lognormal":
                        answer -= transformed

            return float(answer)

        y = self.coordinates([o.value for o in self.rows])
        whitened = solve_triangular(factor, y-mu, lower=True)
        jacobian = y.sum() if self.measure == "lognormal" else 0.
        return float(-.5*(whitened@whitened + len(mu)*log(2*pi))
                     -np.log(factor.diagonal()).sum()-jacobian)

    def simulate(self, values, parameters, rng):
        shift = self.factor_at(parameters) @ rng.standard_normal(len(self.factor))
        if self.contrast is not None:
            return np.asarray(values) + self.contrast.T @ shift

        latent = self.coordinates(values) + shift
        return np.exp(latent) if self.measure in ("log", "lognormal") else latent


def random_intercept_covariance(within_sd, sample_sd, groups):
    """Known variance components for a marginalized Gaussian sample intercept."""
    groups = tuple(groups)
    if not groups or not all(groups) or not (
            isfinite(within_sd) and within_sd > 0 and isfinite(sample_sd) and sample_sd > 0):
        raise ValueError("Require a finite positive variance model and named groups")

    equal = np.equal.outer(groups, groups)
    return within_sd**2*np.eye(len(groups)) + sample_sd**2*equal


class Likelihood:
    def __init__(self, model, experiments, blocks, *, independence, excluded=()):
        self.model, self.blocks, self.excluded = model, tuple(blocks), tuple(excluded)
        if not independence or not self.blocks:
            raise ValueError("Describe cross-block independence and supply measurements")

        self.independence = independence
        experiments = tuple(experiments)
        if len({e.run_id for e in experiments}) != len(experiments):
            raise ValueError("Experiments must have unique run IDs")

        if any(o.status not in (Status.MISSING, Status.UNDEFINED) for o in self.excluded):
            raise ValueError("Excluded rows must carry predeclared missing or undefined status")

        rows = [o for block in self.blocks for o in block.rows]
        all_rows = rows + list(self.excluded)
        if len({o.id for o in all_rows}) != len(all_rows) or len({o.key for o in all_rows}) != len(all_rows):
            raise ValueError("Duplicate observation ID or key")

        groups, instruments = {}, {}
        batch_ids = {e.run_id: e.batch for e in experiments}
        for index, block in enumerate(self.blocks):
            for o in block.rows:
                if batch_ids.get(o.key.event.run_id) != o.batch:
                    raise ValueError("Observation and independent batch identity disagree")

                group = (o.batch, o.sample_group)
                if o.key.instrument and instruments.setdefault((o.key.event, o.key.instrument), group) != group:
                    raise ValueError("An event and instrument may not have conflicting sample lineage")

                previous = groups.setdefault(group, [])
                for j, p in previous:
                    if block.contrast is not None or self.blocks[j].contrast is not None:
                        if index != j:
                            raise ValueError("PSD and derived or repeated data share a sample group")

                    if o.key.event == p.key.event and o.key.channel == p.key.channel:
                        if index != j or block.covariance[block.rows.index(o), block.rows.index(p)] == 0:
                            raise ValueError("Technical repeats require a shared covariance block")

                previous.append((index, o))

        self.requests = tuple((e, Request(tuple(o.key for o in rows if o.key.event.run_id == e.run_id)))
                              for e in experiments if any(o.key.event.run_id == e.run_id for o in rows))

    def predict(self, parameters):
        predictions, failures = {}, []
        for experiment, request in self.requests:
            result = self.model.evaluate(parameters, experiment, request)
            if result.run_id != experiment.run_id:
                failures.append((None, Status.INVALID, "Result run identity mismatch"))

            if result.status != Status.OK:
                failures.append((None, result.status, result.reason))

            by_key = {r.key: r for r in result.readings}
            if len(by_key) != len(result.readings):
                failures.append((None, Status.DUPLICATE, "Duplicate prediction keys"))

            if by_key.keys() - set(request.keys):
                failures.append((None, Status.INCOMPLETE, "Unexpected prediction keys"))

            for key in request.keys:
                reading = by_key.get(key)
                if reading is None:
                    failures.append((key, Status.INCOMPLETE, "Missing authoritative key"))

                else:
                    predictions[key] = reading

        values = []
        for block in self.blocks:
            row_values = []
            for o in block.rows:
                p = predictions.get(o.key)
                row_values.append(None if p is None else p.value)
                if p is None:
                    continue

                if p.status not in (Status.OK, Status.ZERO):
                    failures.append((o.key, p.status, p.reason))

                elif (o.channel.name, o.channel.unit, o.channel.basis) != (
                        p.channel.name, p.channel.unit, p.channel.basis):
                    failures.append((o.key, Status.UNIT, "Prediction unit or basis mismatch"))

                elif p.value is None or not isfinite(p.value) or (
                        p.status == Status.ZERO and p.value != 0):
                    failures.append((o.key, Status.NUMERICAL, "Malformed prediction value"))

            values.append(row_values)

        if failures:
            return Target(failures[0][1], None, failures[0][2], tuple(failures)), values

        return Target(Status.OK, None), values

    def evaluate(self, parameters):
        status, values = self.predict(parameters)
        if status.status != Status.OK:
            return status

        try:
            density = sum(b.density(v, parameters) for b, v in zip(self.blocks, values, strict=True))
            if isfinite(density):
                return Target(Status.OK, density)

        except (ValueError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
            return Target(Status.NUMERICAL, None, str(exc))

        return Target(Status.NUMERICAL, None, "Nonfinite measurement density")
