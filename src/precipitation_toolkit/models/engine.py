"""Native integration for published fed-batch schedules."""
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import ctypes
import json
import numpy as np

from . import particles
from ..data.io import csv_rows, read_csv
from ..data.schema import STATE, RATES

@dataclass(frozen=True)
class PublishedSchedule:
    run_id: str
    pH: float
    temperature_K: float
    cutoff: float
    end: float
    z0: tuple
    liquid0: float
    solvent0: float
    feed_rates: tuple
    samples: tuple
    source: str

    def rates(self, time):
        rates = self.feed_rates if time < self.cutoff else (0.,) * len(RATES)
        return rates[:6], rates[6], rates[7]


def published_schedules(directory, variant):
    data = read_csv(directory)
    source_rows = csv_rows(directory / "inputs/clenahan_recipes.csv")[1]
    sources = {r["run_id"]: r["source"] for r in source_rows}
    initial = {r["run_id"]: r for r in data["initial"]}
    starts = {r["run_id"]: r for r in data["segments"] if float.fromhex(r["start_hex"]) == 0}
    split = json.loads((directory / "inputs/split.json").read_text())
    recipes = split["calibration"] if variant == "baseline" else initial
    schedules = {}

    for run in recipes:
        row = initial[run]
        feed = starts[run]
        events = [e for e in data["events"] if e["run_id"] == run]
        draws = tuple((float.fromhex(e["time_hex"]), float(e["draw_m3"]))
                      for e in events if e["phase"] == "withdrawal")
        end = next(float.fromhex(e["time_hex"]) for e in events if e["phase"] == "end")
        schedules[run] = PublishedSchedule(run, float(feed["pH"]), float(feed["temperature_K"]),
            float.fromhex(feed["stop_hex"]), end, tuple(float(row[k]) for k in STATE[:6]),
            float(row["liquid_m3"]), float(row["solvent_kg"]), tuple(float(feed[k]) for k in RATES),
            draws, sources[run])

    return schedules


class Status(str, Enum):
    OK = "ok"
    INVALID_INPUT = "invalid_input"
    BOUNDARY = "boundary"
    INVALID_STATE = "invalid_state"
    BALANCE = "balance"
    TIME_INTEGRATION = "time_integration"
    WITHDRAWAL = "withdrawal"
    MISSING_EVENT = "missing_event"
    EMPTY = "empty_population"
    ADAPTER = "adapter_error"
    SOLVER = "solver_error"


NATIVE_STATUS = {
    2: (Status.BOUNDARY, "Birth outside support or tail budget exceeded"),
    3: (Status.INVALID_STATE, "Nonfinite or negative rate or inventory"),
    4: (Status.BALANCE, "Component, solvent or aqueous volume closure exceeded tolerance"),
    5: (Status.TIME_INTEGRATION, "Time step stalled or interval step limit exceeded"),
    6: (Status.WITHDRAWAL, "Withdrawal would exhaust the suspension"),
}


@dataclass(frozen=True)
class EventKey:
    run_id: str
    sample: str
    time_s: float
    event: str


@dataclass(frozen=True)
class Result:
    run_id: str
    status: Status
    reason: str
    predictions: dict
    audit: dict


def keys(schedule):
    return (*[EventKey(schedule.run_id, str(i), t, "pre_sample")
              for i, (t, _) in enumerate(schedule.samples, 1)],
            EventKey(schedule.run_id, "End", schedule.end, "end"))


def event_table(s):
    requested = keys(s)
    labels = {key.time_s: i for i, key in enumerate(requested)}
    withdrawals = dict(s.samples)
    times = sorted({0., s.end, s.cutoff, *withdrawals, *np.arange(0., s.end, 900.)})
    table = []
    previous = 0.
    for time in times:
        z, liquid, water = s.rates(previous)
        table.append([time, withdrawals.get(time, 0.), labels.get(time, -1), *z, liquid, water])
        previous = time

    return np.array(table)


class Engine:
    """Evaluate the bundled compact-particle kernel on the published sample schedules."""

    components = ("Ni^2+", "Mn^2+", "Co^2+", "Na+", "SO4^2-", "NH4+")

    def __init__(self, resources, variant):
        self.reference = particles
        self.lib = ctypes.CDLL(str(resources / (variant + ".so")))
        buffer = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self.lib.integrate.argtypes = [ctypes.c_int]*3 + [buffer]*9
        self.lib.integrate.restype = ctypes.c_int
        self.schedules = published_schedules(resources.parent / "published/clenahan", variant)
        self.tables = {run: event_table(schedule) for run, schedule in self.schedules.items()}

    @lru_cache(maxsize=10)
    def grid(self, resolution):
        from .particles import compact_diameter
        dx, low, high, dt = resolution
        if not all(np.isfinite(v) for v in resolution) or not (dx>0 and 0<low<high):
            raise ValueError("Require finite positive spacing and ordered positive diameter bounds")

        if dt <= 0:
            raise ValueError("Maximum time step must be positive")

        grid = self.reference.fixed_grid(dx, low, high)
        return grid, np.pi / 2 * compact_diameter(grid.pivots)**2

    def evaluate(self, run_id, parameters, resolution, backend="sectional", *, distribution=False, delta=(0.,0.)):
        def fail(status, reason):
            return Result(run_id, status, reason, {}, {})

        if run_id not in self.schedules:
            return fail(Status.INVALID_INPUT, "Run is outside the selected recipe set")

        schedule = self.schedules[run_id]
        try:
            k = self.reference.Kinetics(**parameters)
            if not np.isfinite(k.ph_ref):
                raise ValueError("Require a finite reference pH")

            da, db = delta
            if not (np.isfinite(da) and np.isfinite(db)
                    and k.alpha+da >= 0 and k.beta+db >= 0):
                raise ValueError("Invalid individual birth slopes")

            grid, shape = self.grid(tuple(resolution))
            birth_v = float(self.reference.material_volume(k.birth_diameter))
            if not grid.pivots[0] <= birth_v <= grid.pivots[-1]:
                return fail(Status.BOUNDARY, "Birth diameter outside fixed pivot support")

            if backend not in ("sectional", "moments"):
                return fail(Status.INVALID_INPUT, "Unknown backend")

        except (ValueError, TypeError, OverflowError) as exc:
            return fail(Status.INVALID_INPUT, str(exc))

        event_keys = keys(schedule)
        if self.lib is None:
            return fail(Status.INVALID_INPUT, "Compiled library is unavailable")

        reduced = backend == "moments"
        v = grid.pivots
        table = self.tables[run_id]
        states = np.empty((len(event_keys), 5 if reduced else len(v)))
        rows = np.full((len(event_keys), 14), np.nan)
        audits = np.zeros(13)
        try:
            amplification = 10.**(k.alpha*(schedule.pH-k.ph_ref))

        except OverflowError as exc:
            return fail(Status.INVALID_INPUT, str(exc))

        if not np.isfinite(amplification) or amplification <= 0:
            return fail(Status.INVALID_INPUT, "Unrepresentable pH amplification")

        p = np.array([k.kb, k.kg, k.birth_diameter, amplification, k.beta,
                      resolution[3], k.c_ref, k.a_ref, birth_v, grid.ghost, 10.**(da*(schedule.pH-k.ph_ref)), db])
        code = self.lib.integrate(len(v), len(table), reduced, v, grid.growth_spacing,
                                  shape, table, np.array([*schedule.z0, schedule.liquid0,
                                  schedule.solvent0]), p, states, rows, audits)
        if code:
            status, reason = NATIVE_STATUS.get(code, (Status.SOLVER, f"Native status {code}"))
            return Result(run_id, status, reason, {}, {"native_code": code, "closure_max": audits[:8].tolist()})

        if not np.array_equal(rows[:, 0], np.array([e.time_s for e in event_keys])):
            return fail(Status.MISSING_EVENT, "Native backend event mismatch")

        predictions = {}
        for e, state, row in zip(event_keys, states, rows, strict=True):
            if row[13] == 0:
                return fail(Status.EMPTY, f"Undefined population at {e.time_s} s")

            if reduced:
                prediction = dict(d43=state[4]/state[3], gsd=None, dv10=None, dv50=None, dv90=None,
                                  m0=state[0], m1=row[13],
                                  m43=state[4]*(np.pi/6)**(4/3)*1e-24,
                                  **{f"L{i}": value for i, value in enumerate(state)})

            else:
                try:
                    obs = self.reference.observe(v, state)

                except (ArithmeticError, ValueError) as exc:
                    return fail(Status.ADAPTER, str(exc))

                if obs["status"] != "ok":
                    return fail(Status.EMPTY, f"Undefined population at {e.time_s} s")

                prediction = dict(d43=obs["d43_um"], gsd=obs["gsd"],
                                  m0=state.sum(), m1=row[13], m43=v**(4./3) @ state,
                                  **dict(zip(("dv10", "dv50", "dv90"), obs["dv_um"])))
                if distribution:
                    prediction["psd"] = tuple(obs[k] for k in (
                        "diameter_um", "number_fraction", "volume_fraction"))

                prediction["upper_decile_volume"] = obs["volume_fraction"][
                    obs["diameter_um"] >= resolution[1]+.9*(resolution[2]-resolution[1])].sum()

            defined = [prediction[name] for name in ("d43", "m0", "m1", "m43")]
            if not reduced:
                defined.extend(prediction[name] for name in ("gsd", "dv10", "dv50", "dv90"))

            if not all(np.isfinite(value) and value > 0 for value in defined):
                return fail(Status.ADAPTER, f"Invalid prediction at {e.time_s} s")

            tails = {f"tail_{name}": loss/(loss+prediction[name])
                     for name, loss in zip(("m0","m1","m43"), row[4:7], strict=True)}
            predictions[e] = prediction | tails | dict(pool_mol=row[1], liquid_m3=row[2],
                                                         solvent_kg=row[3])

        names = [*(f"{label}_balance_mol" for label in self.components),
                 "liquid_balance_m3", "solvent_balance_kg", "steps", "limited_steps",
                 "zero_pool_steps", "min_scale", "min_noninitial_checkpoint_pool_mol"]
        return Result(run_id, Status.OK, "", predictions, dict(zip(names, audits, strict=True)))

