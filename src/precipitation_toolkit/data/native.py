"""Sectional solver for configurable fed-batch schedules."""
from dataclasses import asdict, dataclass
from math import fsum, isfinite

from .schedule import ScheduleError, project
from .quality import issues_by_run, validate
from .schema import RELEASE, STATE, clock

DENSITY = 3890.
MOLAR_MASS = .09236
STOICH = (.8, .1, .1)
MESH = (.00625, .4, 60., 7.5)
UNITS = {"D43": "m", "D32": "m", "DV10": "m", "DV50": "m", "DV90": "m",
         "GSD": "1", "span": "1", "count": "1", "material_m3": "m3", "M43": "m4",
         "liquid_m3": "m3", "suspension_m3": "m3", "solvent_kg": "kg",
         "solid_mass_kg": "kg", "dry_solid_loading_kg_m3_slurry": "kg/m3",
         "dry_solid_loading_kg_m3_liquid": "kg/m3", "ammonia_N_formal_mol": "mol", "Na_formal_mol": "mol", "sulfate_formal_mol": "mol",
         **{f"{c}_{name}": unit for c in ("Ni", "Mn", "Co") for name, unit in
            (("dissolved_mol", "mol"), ("dissolved_mol_m3", "mol/m3"),
             ("dissolved_mol_kg", "mol/kg"), ("solid_mol", "mol"))}}


@dataclass
class Result:
    run_id: str
    status: str
    reason: str
    events: list
    audit: dict


def project_atoms(diameter, fractions, edges):
    """Mass on [left,right) with final edge included, without interpolation."""
    from bisect import bisect_right

    if (len(edges) < 2 or any(not isfinite(e) or e <= 0 for e in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))
            or len(diameter) != len(fractions) or not diameter
            or any(not isfinite(d) or d < edges[0] or d > edges[-1] for d in diameter)
            or any(not isfinite(w) or w < 0 for w in fractions)
            or abs(fsum(fractions)-1) > 1e-12):
        raise ValueError("Require normalized atoms and positive ordered edges covering all atoms")

    out = [0.] * (len(edges)-1)
    for d, w in zip(diameter, fractions, strict=True):
        out[min(bisect_right(edges, d)-1, len(out)-1)] += w

    return out


class Native:
    def __init__(self, root=None):
        from precipitation_toolkit.models.native import Archive

        self.archive = Archive(root)
        self.engine = self.archive.engine

    def evaluate(self, data, run_id, *, channels=None, distribution=False):
        if channels is not None and set(channels) - UNITS.keys():
            return Result(run_id, "unsupported_capability", "Unsupported observable requested", [], {})

        issues = issues_by_run(data, validate(data))
        if any(i.severity == "error" for i in issues[None] + issues[run_id]):
            return Result(run_id, "invalid_schema", "Resolve intake errors", [], {})

        if run_id not in {r["id"] for r in data["runs"]}:
            return Result(run_id, "invalid_schema", "Unknown run", [], {})

        try:
            schedule = project(data, run_id)

        except ScheduleError as exc:
            return Result(run_id, exc.category, str(exc), [], {})

        try:
            result = self._integrate(schedule, MESH, distribution=distribution)

        except (ArithmeticError, RuntimeError, ValueError) as exc:
            return Result(run_id, "adapter_failure", str(exc), [], {})

        source_ids = {r["source_id"] for t in ("runs", "initial", "segments", "events") for r in data[t]
                      if r.get("run_id", r["id"]) == run_id}
        result.audit["input_sources"] = [s for s in data["sources"] if s["id"] in source_ids]
        if channels is not None:
            for event in result.events:
                event["values"] = {k: v for k, v in event["values"].items() if k in channels}

        return result

    def _integrate(self, schedule, mesh, *, distribution=False, zero=False):
        """Refinement and zero-rate controls are reserved for verification."""
        import numpy as np
        from precipitation_toolkit.models.native import payload_hash

        engine = self.engine
        grid, shape = engine.grid(mesh)
        kin = engine.reference.Kinetics(**self.archive.kinetics)
        delta = self.archive.delta[1]
        birth = float(engine.reference.material_volume(kin.birth_diameter))
        pars = np.array([0. if zero else kin.kb, 0. if zero else kin.kg, kin.birth_diameter,
                         10**(kin.alpha*(schedule.pH-kin.ph_ref)), kin.beta,
                         mesh[3], kin.c_ref, kin.a_ref, birth, grid.ghost, 1., delta])
        v = grid.pivots
        table = np.array(schedule.table)
        counts = np.full((len(schedule.keys), len(v)), np.nan)
        rows = np.full((len(schedule.keys), 14), np.nan)
        audit = np.zeros(13)
        status = engine.lib.integrate(len(v), len(table), 0, v, grid.growth_spacing, shape,
                                      table, np.array(schedule.initial), pars, counts, rows, audit)
        info = dict(model="compact-fed-batch/sectional", version=RELEASE, archive=asdict(self.archive.audit),
                    mesh=mesh, native_code=status, schedule_sha256=payload_hash(asdict(schedule)),
                    native_parameters=pars.tolist(), zero_rate_fixture=zero, native_audit=audit.tolist(),
                    audit_labels=[*engine.components, "liquid_m3", "solvent_kg", "steps", "limited_steps",
                                  "zero_pool_steps", "min_scale", "min_noninitial_checkpoint_pool_mol"])
        events = []
        for key, n, r in zip(schedule.keys, counts, rows, strict=True):
            if not np.isfinite(r).all() or not np.isfinite(n).all():
                continue

            if float(r[0]).hex() != key[2]:
                return Result(schedule.run_id, "event_mismatch", "Native clock mismatch", events, info)

            liquid, solvent, solid = map(float, (r[2], r[3], r[13]))
            mass = solid*DENSITY
            values = dict(liquid_m3=liquid, suspension_m3=liquid+solid, solvent_kg=solvent,
                          count=float(n.sum()), material_m3=solid, M43=float(v**(4/3) @ n),
                          solid_mass_kg=mass, Na_formal_mol=float(r[10]), sulfate_formal_mol=float(r[11]),
                          dry_solid_loading_kg_m3_slurry=mass/(liquid+solid),
                          dry_solid_loading_kg_m3_liquid=mass/liquid, ammonia_N_formal_mol=float(r[12]))
            for name, amount, x in zip(("Ni", "Mn", "Co"), r[7:10], STOICH, strict=True):
                values |= {f"{name}_dissolved_mol": float(amount), f"{name}_dissolved_mol_m3": amount/liquid,
                           f"{name}_dissolved_mol_kg": amount/solvent, f"{name}_solid_mol": x*mass/MOLAR_MASS}

            obs = engine.reference.observe(v, n)
            tail = {k: float(loss/(loss+values[k])) if loss else 0.
                    for k, loss in zip(("count", "material_m3", "M43"), r[4:7], strict=True)}
            item = dict(key=key, status=obs["status"], values=values, escape=tail)
            if obs["status"] == "ok":
                d10, d50, d90 = obs["dv_um"]
                d = obs["diameter_um"] * 1e-6
                volume_weights = obs["volume_fraction"]
                values |= dict(D43=obs["d43_um"]*1e-6, GSD=obs["gsd"], DV10=d10*1e-6,
                               DV50=d50*1e-6, DV90=d90*1e-6, D32=1./(volume_weights @ (1./d)),
                               span=(d90-d10)/d50)
                if distribution:
                    item["atoms"] = dict(diameter_m=d.tolist(), volume=volume_weights.tolist(),
                                         number=obs["number_fraction"].tolist())

            events.append(item)

        if status:
            native_status, reason = self.archive.module.NATIVE_STATUS.get(status, ("solver_failure", str(status)))
            return Result(schedule.run_id, getattr(native_status, "value", native_status), reason, events, info)

        if len(events) != len(schedule.keys):
            return Result(schedule.run_id, "missing_event", "Incomplete native event exchange", events, info)

        info["ledger"] = material_ledger(schedule, events)
        info["event_status"] = [
            {"key": [e[k] for k in ("run_id", "sample_id", "time_hex", "phase")],
             "status": "forcing_marker" if e["phase"] in {"withdrawal", "diagnostic_cutoff"} else "reported"}
            for e in schedule.events]
        return Result(schedule.run_id, "ok", "", events, info)


def atom_cdf(diameter, fractions, points):
    """Right-continuous cumulative mass at query diameters, with point masses at exact pivots."""
    from bisect import bisect_right
    from itertools import accumulate

    if (len(diameter) != len(fractions) or not diameter
            or any(not isfinite(d) or d <= 0 for d in diameter)
            or any(a >= b for a, b in zip(diameter, diameter[1:]))
            or any(not isfinite(w) or w < 0 for w in fractions)
            or abs(fsum(fractions)-1) > 1e-12
            or any(not isfinite(p) for p in points)):
        raise ValueError("Require strictly ordered positive pivots and normalized fractions")

    cumulative = (0., *accumulate(fractions))
    return [cumulative[bisect_right(diameter, p)] for p in points]


def compatible_channel(measurement):
    """Select a modeled channel only after a caller declares the matching observation convention."""
    channel = measurement["channel"]
    basis, method = (measurement[k] for k in ("basis", "method"))
    if channel in {"D43", "D32", "DV10", "DV50", "DV90", "GSD", "span"}:
        if measurement["optics"] == "compact_equivalent" and basis == "volume":
            return channel

    if channel in {"Ni", "Mn", "Co"} and method == "filtered_elemental_total" and measurement["filtration"]:
        if basis == "liquid" and measurement["unit"] in {"mol/m3", "mol/L", "mg/L", "g/L"}:
            return f"{channel}_dissolved_mol_m3"

        if basis == "solvent" and measurement["unit"] == "mol/kg":
            return f"{channel}_dissolved_mol_kg"

    if method == "representative_vessel_inventory" and measurement["workup"]:
        if channel == "solid_mass" and basis == "dry":
            return "solid_mass_kg"

        if channel == "dry_solid_loading" and basis in {"slurry", "liquid"}:
            return f"dry_solid_loading_kg_m3_{basis}"

    return None


def material_ledger(schedule, events):
    """Report reconstructed modeled draw exports alongside native closure diagnostics."""
    draws = {e["time_hex"]: float(e["draw_m3"]) for e in schedule.events if e["phase"] == "withdrawal"}
    keys = [*(f"{c}_dissolved_mol" for c in ("Ni", "Mn", "Co")),
            "Na_formal_mol", "sulfate_formal_mol", "ammonia_N_formal_mol", "liquid_m3", "solvent_kg",
            *(f"{c}_solid_mol" for c in ("Ni", "Mn", "Co")), "count", "solid_mass_kg"]
    removed = dict.fromkeys(keys, 0.)
    ledger = []
    for event in events:
        time_hex, phase = event["key"][2:]
        time = min(clock(time_hex), schedule.cutoff)
        ledger.append({"key": event["key"],
                       "cumulative_feed": dict(zip(STATE, (time*r for r in schedule.feed), strict=True)),
                       "cumulative_draw_exports": removed.copy()})
        if phase == "pre_sample" and time_hex in draws:
            v = event["values"]
            fraction = draws[time_hex] / v["suspension_m3"]
            for key in keys:
                removed[key] += v[key]*fraction

    return ledger
