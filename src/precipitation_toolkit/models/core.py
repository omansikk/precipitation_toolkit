"""Generic scalar prediction and optional state contracts. Seconds and SI exchange."""
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
from typing import Callable, Mapping, Protocol


class Status(str, Enum):
    OK = "ok"
    ZERO = "zero"
    MISSING = "missing"
    CENSORED = "censored"
    UNSUPPORTED = "unsupported"
    UNDEFINED = "physical_undefined"
    EMPTY = "empty_population"
    INVALID = "invalid_input"
    SUPPORT = "outside_prior_support"
    NUMERICAL = "numerical_failure"
    CHEMISTRY = "chemistry_infeasible"
    ESCAPE = "domain_escape"
    INCOMPLETE = "incomplete_output"
    DUPLICATE = "duplicate_output"
    TIMEOUT = "timeout"
    UNIT = "unit_mismatch"


class DiagnosticStatus(str, Enum):
    UNAVAILABLE = "unavailable"
    PROVIDED = "provided"
    PASSED = "passed"
    FAILED = "failed"


class Mode(str, Enum):
    SIMULATION = "simulation"
    LOOKUP = "archived_lookup"


@dataclass(frozen=True)
class Event:
    run_id: str
    sample: str
    time_s: float
    phase: str
    order: int = field(default=0, compare=False)

    def __post_init__(self):
        if not isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("Invalid event time")

        object.__setattr__(self, "time_s", float(self.time_s))

    @property
    def archived(self):
        return self.run_id, self.sample, self.time_s.hex(), self.phase


@dataclass(frozen=True)
class Channel:
    name: str
    unit: str
    basis: str
    original_unit: str | None = None


@dataclass(frozen=True)
class Key:
    event: Event
    channel: str
    instrument: str = ""
    replicate: str = ""


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str
    basis: str
    original_unit: str | None = None
    original_value: float | None = None


@dataclass(frozen=True)
class Forcing:
    kind: str
    knots: tuple[tuple[float, Quantity], ...] = ()
    source: str = ""


@dataclass(frozen=True)
class Experiment:
    run_id: str
    kind: str
    forcing: Forcing
    initial: tuple[tuple[str, Quantity], ...] = ()
    source: str = ""
    batch: str = ""
    time_origin: str = "run start"


@dataclass(frozen=True)
class Series:
    start_s: float
    end_s: float
    channel: str


@dataclass(frozen=True)
class Request:
    keys: tuple[Key, ...]
    series: tuple[Series, ...] = ()
    uncertain_time_policy: str = "reject"
    time_uncertainty_s: tuple[tuple[Event, float], ...] = ()


@dataclass(frozen=True)
class Options:
    seed: int | None = None
    name: str = "default"


@dataclass(frozen=True)
class Capabilities:
    channels: Mapping[str, Channel]
    experiments: frozenset[str]
    forcing: frozenset[str]
    phases: frozenset[str]
    arbitrary_times: bool
    continuous: bool
    deterministic: bool
    seeds: bool
    gradients: bool
    batching: bool
    parallel_safe: bool
    internal_state: bool
    diagnostics: bool
    mode: Mode


@dataclass(frozen=True)
class Reading:
    key: Key
    channel: Channel
    value: float | None
    status: Status = Status.OK
    reason: str = ""


@dataclass(frozen=True)
class Audit:
    model: str
    version: str
    source_hash: str
    config_hash: str
    environment_hash: str
    diagnostics: DiagnosticStatus = DiagnosticStatus.UNAVAILABLE
    native_status: str | None = None
    details: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class Result:
    run_id: str
    status: Status
    audit: Audit
    readings: tuple[Reading, ...] = ()
    reason: str = ""
    states: Mapping[Event, object] = field(default_factory=dict)


class Model(Protocol):
    capabilities: Capabilities

    def evaluate(self, parameters: Mapping[str, float], experiment: Experiment,
                 request: Request, options: Options = Options()) -> Result: ...


class StateModel(Model, Protocol):
    def states(self, parameters: Mapping[str, float], experiment: Experiment,
               request: Request) -> Mapping[Event, object]: ...


def digest(value: bytes) -> str:
    return sha256(value).hexdigest()


def execution_audit(audit, parameters, experiment, request, options):
    payload = dict(parameters=dict(parameters), experiment=asdict(experiment),
                   request=asdict(request), options=asdict(options))
    try:
        fingerprint = digest(json.dumps(payload, sort_keys=True, allow_nan=False).encode())

    except (ValueError, TypeError):
        return audit

    return replace(audit, details=dict(audit.details) | {"invocation_hash": fingerprint})


def preflight(cap, experiment, request, options):
    if (experiment.kind not in cap.experiments or experiment.forcing.kind not in cap.forcing
            or options.seed is not None and not cap.seeds or options.name != "default"
            or request.series and not cap.continuous
            or request.uncertain_time_policy != "reject" or request.time_uncertainty_s):
        return Status.UNSUPPORTED, "Unsupported experiment, forcing, sampling or options"

    if not request.keys:
        return Status.INVALID, "Empty point request"

    if len(set(request.keys)) != len(request.keys):
        return Status.DUPLICATE, "Duplicate request keys"

    if any(k.event.run_id != experiment.run_id for k in request.keys):
        return Status.INVALID, "Run identity mismatch"

    if any(k.channel not in cap.channels or k.event.phase not in cap.phases for k in request.keys):
        return Status.UNSUPPORTED, "Unsupported channel or event phase"

    return Status.OK, ""


def reconcile(experiment, request, audit, readings=(), status=Status.OK, reason="", states=None):
    """Preserve valid partial records and emit explicit statuses for absent channels."""
    readings = tuple(readings)
    expected = set(request.keys)
    received = set()
    clean = []
    issues = []
    for row in readings:
        if row.key in received:
            issues.append((Status.DUPLICATE, f"Duplicate prediction {row.key}"))
            continue

        received.add(row.key)
        if row.key not in expected:
            issues.append((Status.INCOMPLETE, f"Unexpected prediction {row.key}"))
            continue

        if row.status in (Status.OK, Status.ZERO):
            if row.value is None or not isfinite(row.value) or (row.status == Status.ZERO and row.value != 0):
                row = Reading(row.key, row.channel, None, Status.NUMERICAL, "Invalid numerical output")

            elif row.value == 0:
                row = Reading(row.key, row.channel, 0., Status.ZERO)

        if row.status not in (Status.OK, Status.ZERO, Status.UNDEFINED):
            issues.append((row.status, row.reason))

        clean.append(row)

    if expected - received:
        issues.append((Status.INCOMPLETE, "Missing requested predictions"))
        clean.extend(Reading(k, Channel(k.channel, "", ""), None,
                             status if status != Status.OK else Status.MISSING, reason)
                     for k in request.keys if k not in received)

    if status == Status.OK and issues:
        status, reason = issues[0]

    return Result(experiment.run_id, status, audit, tuple(clean), reason, states or {})


class CallableModel:
    """Observable-only bridge. The callable returns iterable Reading records."""
    def __init__(self, capabilities: Capabilities, call: Callable, audit: Audit,
                 validate: Callable, *, fixed_events: frozenset[Event] = frozenset()):
        if capabilities.internal_state or capabilities.continuous:
            raise ValueError("CallableModel supports observable-only point requests")

        if not capabilities.arbitrary_times and not fixed_events:
            raise ValueError("A fixed-event callable must declare its events")

        self.fixed_events = fixed_events
        self.capabilities, self.call, self.audit, self.validate = capabilities, call, audit, validate

    def evaluate(self, parameters, experiment, request, options=Options()):
        status, reason = preflight(self.capabilities, experiment, request, options)
        if status != Status.OK:
            return Result(experiment.run_id, status, self.audit, reason=reason)

        if not self.capabilities.arbitrary_times and any(k.event not in self.fixed_events for k in request.keys):
            return Result(experiment.run_id, Status.UNSUPPORTED, self.audit, reason="Unsupported fixed event")

        try:
            self.validate(parameters)

        except (ValueError, TypeError) as exc:
            return Result(experiment.run_id, Status.INVALID, self.audit, reason=str(exc))

        rows = []
        try:
            for row in self.call(parameters, experiment, request, options):
                expected = self.capabilities.channels.get(row.key.channel)
                if expected is not None and (expected.name, expected.unit, expected.basis) != (
                        row.channel.name, row.channel.unit, row.channel.basis):
                    row = Reading(row.key, row.channel, None, Status.UNIT, "Channel definition mismatch")

                rows.append(row)

        except TimeoutError as exc:
            status, reason = Status.TIMEOUT, str(exc)

        except Exception as exc:
            status, reason = Status.NUMERICAL, f"{type(exc).__name__}: {exc}"

        audit = execution_audit(self.audit, parameters, experiment, request, options)
        return reconcile(experiment, request, audit, rows, status, reason)
