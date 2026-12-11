"""Evaluate the packaged sectional and moment models on published fed-batch recipes."""
from dataclasses import replace
from .. import __version__
from . import engine
import json
import os
from pathlib import Path
import platform
import sys
from math import isfinite
from types import MappingProxyType

from .core import (Audit, Capabilities, Channel, DiagnosticStatus, Event, Experiment, Forcing,
                   Key, Mode, Options, Quantity, Reading, Request, Result, Status, digest,
                   preflight, reconcile)
from .history import REFERENCE_PARAMETERS
from .parameters import validate

MESH = (.00625, .4, 60., 7.5)
UNITS = {
    "d43": Channel("d43", "m", "compact optical volume D[4,3]", "µm"),
    "d32": Channel("d32", "m", "compact optical surface D[3,2]", "µm"),
    "gsd": Channel("gsd", "1", "volume-weighted exp(sd(log d))"),
    **{f"dv{i}": Channel(f"dv{i}", "m", "compact optical volume quantile", "µm")
       for i in (10, 50, 90)},
    "m0": Channel("m0", "1", "extensive particle count"),
    "m1": Channel("m1", "m^3", "extensive compact solid material volume"),
    "m43": Channel("m43", "m^4", "extensive material-volume moment of order 4/3"),
}
METRE_CHANNELS = {"d32", "d43", "dv10", "dv50", "dv90"}
TAIL = ("tail_m0", "tail_m1", "tail_m43")
INVENTORY = ("pool_mol", "liquid_m3", "solvent_kg")
FAILURES = {
    "invalid_input": Status.INVALID, "boundary": Status.ESCAPE, "empty_population": Status.EMPTY,
    "missing_event": Status.INCOMPLETE, "balance": Status.NUMERICAL,
}


def read(path):
    return json.loads(path.read_text())


def payload_hash(payload):
    return digest(json.dumps(payload, sort_keys=True).encode())


def check_pins(root):
    pin_file = Path(__file__).with_name("native.sha256")
    for line in pin_file.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if digest((root.parent.parent / relative).read_bytes()) != expected:
            raise ValueError(f"Archive digest mismatch: {relative}")

    return digest(pin_file.read_bytes())


class Archive:
    """Published recipes on a fixed mesh, with reference or baseline kinetics."""
    parameter_specs = REFERENCE_PARAMETERS

    def __init__(self, root=None, backend="sectional", *, release="reference"):
        if backend not in ("sectional", "moments") or release not in ("reference", "baseline"):
            raise ValueError("Unsupported archive or backend")

        if root is None:
            root = Path(__file__).resolve().parents[1] / "_assets/native"

        root = Path(root).resolve()
        source_hash = check_pins(root)
        import numpy
        import scipy

        self.module = engine
        self.engine = engine.Engine(root, release)
        state = read(root / "kinetics.json")[release]
        self.coordinates = tuple(state["x"])
        self.kinetics = state["kinetics"]
        self.delta = (0., state["delta_beta"])
        model_id = f"compact-fed-batch/{release}/{backend}"
        if release == "baseline":
            self.parameter_specs = tuple(replace(p, owner="baseline kinetics") for p in REFERENCE_PARAMETERS)

        self.kinetics = MappingProxyType(self.kinetics)
        self.parameters = MappingProxyType({k:v for k,v in self.kinetics.items() if k != "beta"} | {
            "beta_g": self.coordinates[4], "beta_b": self.coordinates[5], "p": 1.})
        self.backend = backend
        self.native_options = {"delta": self.delta} if release == "reference" else {}
        allowed = {"d43", "d32", "m0", "m1", "m43"} if backend == "moments" else set(UNITS)-{"d32"}
        self.capabilities = Capabilities(
            {c: UNITS[c] for c in sorted(allowed)}, frozenset({"clenahan_frozen"}),
            frozenset({"archived_charge_preserving"}), frozenset({"pre_sample","end"}),
            False, False, True, False, False, False, False, False, True, Mode.SIMULATION)
        environment = dict(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                           platform=platform.platform(), libc=platform.libc_ver(),
                           threads={k:os.environ.get(k) for k in (
                               "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
        self.audit = Audit(model_id, __version__, source_hash,
                           payload_hash((self.kinetics.copy(), self.coordinates, MESH)),
                           payload_hash(environment))
        self._events = {}
        self._experiments = {}
        self._schedule_hashes = {}
        for run, schedule in self.engine.schedules.items():
            self._events[run] = tuple(Event(k.run_id, k.sample, k.time_s, k.event)
                                      for k in self.module.keys(schedule))
            initial = (
                ("liquid", Quantity(schedule.liquid0, "m^3", "initial liquid")),
                ("solvent", Quantity(schedule.solvent0, "kg", "initial solvent")),
                *((name, Quantity(z, "mol", "initial formal component"))
                  for name,z in zip(self.engine.components, schedule.z0, strict=True)),
            )
            self._experiments[run] = Experiment(
                run, "clenahan_frozen", Forcing("archived_charge_preserving", source=schedule.source),
                initial, schedule.source, batch=run)
            self._schedule_hashes[run] = payload_hash(self.forcing_payload(run))

    @property
    def recipes(self):
        return tuple(sorted(self._events))

    def experiment(self, run):
        return self._experiments[run]

    def forcing_payload(self, run):
        """Binary64 SI schedule custody, including withdrawal phase."""
        schedule = self.engine.schedules[run]
        return dict(ph=float(schedule.pH).hex(), temperature_K=float(schedule.temperature_K).hex(),
                    cutoff_hex=float(schedule.cutoff).hex(), end_hex=float(schedule.end).hex(),
                    source=schedule.source,
                    initial=[float(v).hex() for v in (*schedule.z0, schedule.liquid0, schedule.solvent0)],
                    event_table=[[float(v).hex() for v in row] for row in self.engine.tables[run]],
                    keys=[[run, e.sample, e.phase, e.time_s.hex()] for e in self._events[run]])

    def cutoff(self, run):
        return Event(run, "feed_cutoff", self.engine.schedules[run].cutoff, "diagnostic_cutoff")

    def request(self, run, *channels):
        return Request(tuple(Key(e, c) for e in self._events[run] for c in channels))

    def direct(self, run):
        return self.engine.evaluate(run, self.kinetics, MESH, self.backend, **self.native_options)

    def evaluate(self, parameters, experiment, request, options=Options()):
        status, reason = preflight(self.capabilities, experiment, request, options)
        run = experiment.run_id
        if status != Status.OK:
            return Result(run, status, self.audit, reason=reason)

        if (experiment != self._experiments.get(run)
                or any(k.event not in self._events[run] for k in request.keys)):
            return Result(run, Status.UNSUPPORTED, self.audit, reason="Require exact frozen experiment and event")

        try:
            validate(self.parameter_specs, parameters)
            if parameters != self.parameters:
                raise ValueError("Parameter values differ from pinned archive state")

        except (ValueError, TypeError) as exc:
            return Result(run, Status.INVALID, self.audit, reason=str(exc))

        try:
            raw = self.direct(run)

        except Exception as exc:
            status = Status.TIMEOUT if isinstance(exc, TimeoutError) else Status.NUMERICAL
            audit = replace(self.audit, details=dict(mesh_dx_low_high_dt=MESH,
                            schedule_hash=self._schedule_hashes[run]))
            return reconcile(experiment, request, audit, status=status,
                             reason=f"{type(exc).__name__}: {exc}")

        rows = {Event(k.run_id, k.sample, k.time_s, k.event): row
                for k,row in raw.predictions.items()}
        status = FAILURES.get(raw.status.value, Status.NUMERICAL)
        reason = raw.reason
        checks = DiagnosticStatus.PROVIDED if raw.audit else DiagnosticStatus.UNAVAILABLE
        if raw.status.value == "ok":
            checks = DiagnosticStatus.PASSED
            status = Status.OK
            if tuple(rows) != self._events[run]:
                status, reason = Status.INCOMPLETE, "Native event sequence differs"

            elif any(not 0 <= v <= (1e-12 if k == "liquid_balance_m3" else 1e-9)
                     for k,v in raw.audit.items() if "balance" in k):
                status, reason = Status.NUMERICAL, "Native closure gate failed"

            elif any(not 0 <= row[m] <= 1e-10
                     for row in rows.values() for m in TAIL):
                status, reason = Status.ESCAPE, "Native escape gate failed"

            elif any(not isfinite(row[m]) or row[m] < 0
                     for row in rows.values() for m in INVENTORY):
                status, reason = Status.NUMERICAL, "Invalid native inventory"

            if status != Status.OK:
                checks = DiagnosticStatus.FAILED

        records = []
        for key in request.keys:
            if key.event in rows:
                row, c = rows[key.event], key.channel
                value = row["L3"]/row["L2"] if c == "d32" else row[c]
                exchange = float(value) * 1e-6 if c in METRE_CHANNELS else float(value)
                if isfinite(exchange) and exchange > 0.:
                    records.append(Reading(key, UNITS[c], exchange))

                else:
                    status, reason = Status.NUMERICAL, "Invalid native scalar projection"
                    records.append(Reading(key, UNITS[c], None, status, reason))

        details = dict(mesh_dx_low_high_dt=MESH, mesh_units=("µm","µm","µm","s"),
                       cutoff_key=self.cutoff(run).archived, schedule_hash=self._schedule_hashes[run],
                       native_audit={k: float(v) if k != "closure_max" else v for k,v in raw.audit.items()},
                       event_diagnostics=[(e.archived, {k:float(v) for k,v in row.items()
                                          if k.startswith("tail_") or k in ("pool_mol","liquid_m3","solvent_kg")})
                                          for e,row in rows.items()])
        audit = replace(self.audit, diagnostics=checks, native_status=raw.status.value, details=details)
        if status == Status.OK:
            # Preflight and exact native event validation guarantee one reading per key.
            return Result(run, status, audit, tuple(records))

        return reconcile(experiment, request, audit, records, status, reason)
