"""Intake consistency checks and per-run readiness. No scoring."""
from collections import Counter, defaultdict
from dataclasses import asdict
from math import fsum, log, log10

from .schema import (Issue, METALS, PHASES, PSD_TOL, RATES, REQUIRED, ROLES, SCALARS,
                     STATE, TABLES, clock, convert, event_key, number)

PSD_KINDS = {"fraction", "percent", "density_d", "density_ln_d", "density_log10_d", "cdf"}
LENGTHS = {"m", "mm", "um", "nm"}
REPEATS = {"independent", "technical", "unknown", "none"}
CLOCKS = {"start_hex", "stop_hex", "time_hex"}
QUANTITIES = set(STATE + RATES) | {
    "ni_fraction", "mn_fraction", "co_fraction", "seed_mass_kg", "suspension_m3",
    "pH", "temperature_K", "overflow_m3_s", "draw_m3", "time_uncertainty_s",
    "order", "loq", "uncertainty", "left", "right", "value"}


def validate(data):
    issues = []
    if set(data) != set(TABLES):
        return [Issue("error", "invalid_schema", "", "", "", "Use canonical tables with empty lists for absent tables")]

    indexes = {}
    def issue(category, table, r, message, severity="error"):
        issues.append(Issue(severity, category, table, r.get("id", ""), r.get("locator", ""), message))

    for table, columns in TABLES.items():
        rows = data.get(table, [])
        indexes[table] = {r.get("id"): r for r in rows}
        counts = Counter(r.get("id") for r in rows)
        for r in rows:
            if set(r) != set(columns):
                issue("invalid_schema", table, r, "Unexpected row fields")
                continue

            absent = [c for c in REQUIRED[table].split() if not r[c]]
            if absent:
                issue("invalid_schema", table, r, "Missing " + ", ".join(absent))

            if counts[r["id"]] > 1:
                issue("invalid_schema", table, r, "Duplicate stable ID")

            for c in CLOCKS & r.keys():
                try:
                    if r[c]:
                        clock(r[c])

                except ValueError:
                    issue("invalid_schema", table, r, f"Invalid {c}")

            for c in QUANTITIES & r.keys():
                try:
                    if r[c] and (number(r[c]) < 0 or c in {"temperature_K", "loq", "left", "right"}
                                 and number(r[c]) == 0):
                        raise ValueError()

                except ValueError:
                    issue("invalid_schema", table, r, f"Invalid quantity {c}")

            if table == "sources":
                if len(r["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in r["sha256"]):
                    issue("invalid_schema", table, r, "Expected lowercase SHA-256")

                continue

            if r["source_id"] and r["source_id"] not in indexes["sources"]:
                issue("invalid_schema", table, r, "Unknown source")

            if not all(r[c] for c in ("source_id", "locator", "role")):
                issue("missing_provenance", table, r, "Provide digest-linked source, locator and role", "warning")

            if r["role"] and r["role"] not in ROLES:
                issue("invalid_schema", table, r, "Unknown lineage role")

    if any(i.message == "Unexpected row fields" for i in issues):
        return issues

    links = {"initial": ("run_id", "runs"), "segments": ("run_id", "runs"),
             "events": ("run_id", "runs"), "measurements": ("event_id", "events"),
             "psd": ("measurement_id", "measurements")}
    for table, (field, parent) in links.items():
        for r in data[table]:
            if r[field] not in indexes[parent]:
                issue("invalid_schema", table, r, f"Unknown {field}")

    for r in data["runs"]:
        if r["repeat_type"] and r["repeat_type"] not in REPEATS:
            issue("invalid_schema", "runs", r, "Unknown run repeat classification")

        if r["repeat_type"] in {"independent", "technical"} and not r["batch_id"]:
            issue("invalid_schema", "runs", r, "Declared repeat classification requires batch identity")

        if r["seed_psd_id"] and (r["seed_psd_id"] not in indexes["measurements"]
                             or indexes["measurements"][r["seed_psd_id"]]["channel"] != "PSD"):
            issue("invalid_schema", "runs", r, "Seed PSD must reference a PSD measurement")

        composition = [r[k] for k in ("ni_fraction", "mn_fraction", "co_fraction")]
        if all(composition):
            try:
                if abs(fsum(map(number, composition))-1) > 1e-12:
                    issue("invalid_schema", "runs", r, "Declared metal fractions must sum to one")

            except ValueError:
                pass  # The quantity check already records this field.

    known = defaultdict(list)
    for r in data["segments"]:
        if not (r["start_hex"] and r["stop_hex"]):
            issue("missing_forcing", "segments", r, "Segment clock is incomplete", "warning")
            continue

        try:
            start, stop = clock(r["start_hex"]), clock(r["stop_hex"])

        except ValueError:
            continue

        if start >= stop:
            issue("invalid_schema", "segments", r, "Segment stop must follow its start")

        known[r["run_id"]].append((start, stop, r["id"], r))

    for segments in known.values():
        previous = None
        for start, stop, _, r in sorted(segments, key=lambda x: x[:3]):
            if previous is not None and start < previous:
                issue("invalid_schema", "segments", r, "Forcing segments overlap")

            if previous is not None and start > previous:
                issue("missing_forcing", "segments", r, "Forcing has an explicit gap", "warning")

            previous = max(previous, stop) if previous is not None else stop

    for r in data["initial"]:
        try:
            if r["suspension_m3"] and r["liquid_m3"] and number(r["suspension_m3"]) < number(r["liquid_m3"]):
                issue("invalid_schema", "initial", r, "Suspension volume is smaller than liquid volume")

        except ValueError:
            pass

    event_keys = Counter(event_key(e) for e in data["events"] if e["time_hex"])
    slots = Counter((e["run_id"], e["time_hex"], e["order"])
                    for e in data["events"] if e["time_hex"] and e["order"])
    for e in data["events"]:
        phase = PHASES.get(e["phase"])
        if phase is None or e["order"] and e["order"] != str(phase):
            issue("invalid_schema", "events", e, "Unknown phase or phase order mismatch")

        if e["time_hex"] and event_keys[event_key(e)] > 1:
            issue("invalid_schema", "events", e, "Duplicate exact event key")

        if e["time_hex"] and e["order"] and slots[(e["run_id"], e["time_hex"], e["order"])] > 1:
            issue("invalid_schema", "events", e, "Ambiguous same-clock event order")

        if e["draw_m3"] and e["phase"] != "withdrawal":
            issue("invalid_schema", "events", e, "Draw belongs on withdrawal event")

        if not e["time_hex"]:
            issue("unknown_clock", "events", e, "Time unavailable", "warning")

    groups = defaultdict(list)
    for r in data["psd"]:
        groups[r["measurement_id"]].append(r)

    for r in data["measurements"]:
        channel, censor = r["channel"], r["censor"]
        if censor not in {"observed", "below_loq", "above_loq", "missing"}:
            issue("invalid_schema", "measurements", r, "Unknown censor code")

        if (censor in {"below_loq", "above_loq"} and not r["loq"]
                or censor != "observed" and r["value"] or censor == "missing" and r["loq"]):
            issue("invalid_schema", "measurements", r, "Invalid censored/missing record")

        if (r["repeat_type"] not in REPEATS or r["repeat_type"] == "technical" and not r["repeat_group"]
                or r["dependence"] not in {"", "iid", "dependent", "unknown"}):
            issue("invalid_schema", "measurements", r, "Invalid repeat or dependence metadata")

        if channel == "PSD":
            if r["value"] or (censor != "observed" and groups[r["id"]]):
                issue("invalid_schema", "measurements", r, "PSD values belong in bins for an observed record")

            if censor == "observed":
                try:
                    psd_mass(r, groups[r["id"]])

                except ValueError as exc:
                    issue("invalid_psd", "measurements", r, str(exc))

            continue

        if groups[r["id"]]:
            issue("invalid_schema", "measurements", r, "Bins require a PSD parent")

        if censor == "missing":
            continue

        try:
            if censor == "observed" and not r["value"]:
                raise ValueError("Observed row requires a value")

            if not r["basis"]:
                raise ValueError("Declare the observation basis")

            v, _ = convert(r["value"] or r["loq"] or "0", channel, r["unit"], r["basis"])
            if r["loq"]:
                convert(r["loq"], channel, r["unit"], r["basis"])

            if r["uncertainty"]:
                convert(r["uncertainty"], channel, r["unit"], r["basis"])

            if channel in SCALARS - {"span"} and (v <= 0 or channel == "GSD" and v < 1):
                raise ValueError("Size must be positive and GSD at least one")

            if channel in METALS and not r["filtration"]:
                issue("missing_measurement_metadata", "measurements", r, "Filtration condition unavailable", "warning")

            if channel == "ammonia_N" and r["method"] not in {"operational_total", "operational_free"}:
                raise ValueError("Declare operational_total or operational_free ammonia-N")

        except ValueError as exc:
            issue("unit_or_value", "measurements", r, str(exc))

    if not any(i.severity == "error" for i in issues):
        scalars_by_event = defaultdict(list)
        for scalar in data["measurements"]:
            if scalar["channel"] in {"DV10", "DV50", "DV90"}:
                scalars_by_event[scalar["event_id"]].append(scalar)

        for psd in (m for m in data["measurements"] if m["channel"] == "PSD"):
            for scalar in scalars_by_event[psd["event_id"]]:
                if quantile_bin_check(psd, groups[psd["id"]], scalar) == "outside_quantile_bin_support":
                    issue("conditional_inconsistency", "measurements", scalar,
                          f"Quantile outside the support of compatible PSD record {psd['id']}", "warning")

    return issues


def psd_mass(measurement, bins):
    kind = measurement["method"]
    if (measurement["unit"] not in LENGTHS or measurement["basis"] not in {"number", "volume", "mass"}
            or kind not in PSD_KINDS or not bins):
        raise ValueError("PSD needs observed bins, edge unit, weighting and representation")

    previous, cumulative = 0., 0.
    masses = []
    for r in bins:
        left, right, value = (number(r[k]) for k in ("left", "right", "value"))
        if not (0 < left < right and left >= previous and value >= 0):
            raise ValueError(f"{r['id']}: bins must be positive, ordered and nonoverlapping")

        mass = value
        if kind == "percent":
            mass = value / 100

        elif kind == "density_d":
            mass = value * (right-left)

        elif kind in {"density_ln_d", "density_log10_d"}:
            fn = log if kind == "density_ln_d" else log10
            mass = value * (fn(right)-fn(left))

        elif kind == "cdf":
            if left != previous and previous != 0:
                raise ValueError("Cumulative bins must be contiguous")

            mass = value - cumulative
            cumulative = value

        if mass < 0:
            raise ValueError("CDF must be nondecreasing")

        masses.append(mass)
        previous = right

    if abs(fsum(masses) - 1) > PSD_TOL:
        raise ValueError(f"PSD mass {fsum(masses):.12g} differs from one by more than {PSD_TOL}")

    return masses


def issues_by_run(data, issues):
    events = {e.get("id"): e.get("run_id") for e in data.get("events", [])}
    measurements = {m.get("id"): events.get(m.get("event_id")) for m in data.get("measurements", [])}
    lookup = {
        "runs": {r.get("id"): r.get("id") for r in data.get("runs", [])},
        **{t: {r.get("id"): r.get("run_id") for r in data.get(t, [])} for t in ("events", "initial", "segments")},
        "measurements": measurements,
        "psd": {r.get("id"): measurements.get(r.get("measurement_id")) for r in data.get("psd", [])},
    }
    by_run = defaultdict(list)
    for i in issues:
        by_run[lookup.get(i.table, {}).get(i.row)].append(i)

    return by_run


def readiness(data):
    from .native import compatible_channel
    from .schedule import ScheduleError, project

    issues = validate(data)
    if any(i.message in {"Unexpected row fields", "Use canonical tables with empty lists for absent tables"}
           for i in issues):
        return {"runs": [], "issues": [asdict(i) for i in issues]}

    scoped = issues_by_run(data, issues)
    events = {e["id"]: e for e in data["events"]}
    measures = defaultdict(list)
    for m in data["measurements"]:
        if m["event_id"] in events:
            measures[events[m["event_id"]]["run_id"]].append(m)

    result = []
    for run in data["runs"]:
        run_id = run["id"]
        bad = any(i.severity == "error" for i in scoped[None] + scoped[run_id])
        ms = measures[run_id]
        observed = {m["channel"] for m in ms if m["censor"] == "observed"}
        exact_scalars = [m for m in ms if m["channel"] in SCALARS and m["censor"] == "observed"
                         and events[m["event_id"]]["time_hex"]
                         and events[m["event_id"]]["time_uncertainty_s"] == ""]
        keys = Counter((m["event_id"], m["channel"]) for m in ms)
        iid = bool(exact_scalars) and len(exact_scalars) == len(ms) and all(
            m["repeat_type"] == "independent" and m["dependence"] == "iid"
            and m["uncertainty"] == "" and keys[m["event_id"], m["channel"]] == 1
            and m["value"] and float(m["value"]) > 0 for m in ms) if not bad else False
        schedule, reason = "invalid_schema", "Resolve intake errors first"
        if not bad:
            try:
                project(data, run_id)
                schedule, reason = "projectable", "Bounded native preflight passed"

            except ScheduleError as exc:
                schedule, reason = exc.category, str(exc)

        channels = {native for m in ms if m["censor"] == "observed"
                    and events[m["event_id"]]["time_hex"] and not events[m["event_id"]]["time_uncertainty_s"]
                    if (native := compatible_channel(m))}
        candidates = sorted(channels) if schedule == "projectable" else []
        psd_status = "absent" if "PSD" not in observed else "requires compatible optics and exact event"
        if bad:
            psd_status = "intake_error"

        elif schedule == "projectable" and any(
                m["channel"] == "PSD" and m["basis"] in {"number", "volume"}
                and m["optics"] == "compact_equivalent" and m["censor"] == "observed"
                and events[m["event_id"]]["phase"] in {"pre_sample", "post_sample", "end"}
                and events[m["event_id"]]["time_hex"] for m in ms):
            psd_status = "candidate; atom support must be covered by measured edges"

        result.append(dict(run_id=run_id, descriptive_psd="PSD" in observed and not bad,
                           exact_scalar_candidates=len(exact_scalars) if not bad else 0,
                           native_measurement_candidates=candidates,
                           historical_scalar_replay=run["regime"] == "historical_nominal" and not bad,
                           full_psd=psd_status,
                           dissolved_solid_channels=sorted(observed & (METALS | {"solid_mass", "solid_loading",
                                                            "dry_solid_loading", "recovered_dry_mass", "solid_composition"})),
                           measurement_counts=dict(Counter(m["censor"] for m in ms)),
                           analytical_mapping="requires filtered/workup and unit-basis match",
                           native=schedule, native_reason=reason,
                           external="model-declared compatibility" if not bad else "invalid_schema",
                           iid_measurement_candidate=iid, likelihood="requires complete event requests and matching predictions",
                           measured_mass_ledger="requires independent delivered/recovered inventory and workup"))

    return {"runs": result, "issues": [asdict(i) for i in issues]}


def recovered_inventory_check(delivered_mol, recovered_mol, *, delivered_uncertainty_mol,
                              recovered_uncertainty_mol, initial_included, representative,
                              same_element_and_boundary, source):
    """Compare independently assayed elemental inventories using supplied interval half-widths."""
    if not (initial_included and representative and same_element_and_boundary and source):
        return {"status": "insufficient_evidence", "source": source}

    if any(v is None for v in (delivered_mol, recovered_mol, delivered_uncertainty_mol,
                               recovered_uncertainty_mol)):
        return {"status": "missing_measurement", "source": source}

    delivered, recovered, du, ru = map(number, (delivered_mol, recovered_mol,
                                               delivered_uncertainty_mol, recovered_uncertainty_mol))
    if min(delivered, recovered, du, ru) < 0:
        raise ValueError("Nonnegative elemental inventories and interval widths required")

    gap = recovered - ru - delivered - du
    return {"status": "recovery_exceeds_inventory" if gap > 0 else "conditionally_consistent",
            "source": source, "lower_recovery_minus_upper_delivery_mol": gap}


def quantile_bin_check(psd, bins, scalar):
    """Conditional compatibility against bin support for a separately declared same-curve quantile."""
    matched = (scalar["channel"] in {"DV10", "DV50", "DV90"}
               and scalar["censor"] == "observed" and psd["censor"] == "observed"
               and scalar["method"] == "same_curve_inverse_cdf"
               and all(psd[key] and psd[key] == scalar[key]
                       for key in ("event_id", "instrument", "optics", "dispersion"))
               and psd["basis"] == scalar["basis"] == "volume")
    if not matched:
        return "comparison_unavailable"

    p = int(scalar["channel"][2:]) / 100
    value, _ = convert(scalar["value"], scalar["channel"], scalar["unit"], "volume")
    scale, _ = convert("1", scalar["channel"], psd["unit"], "volume")
    cumulative = 0.
    for mass, b in zip(psd_mass(psd, bins), bins, strict=True):
        if cumulative < p + PSD_TOL and cumulative + mass >= p - PSD_TOL:
            if number(b["left"])*scale <= value <= number(b["right"])*scale:
                return "consistent_with_bin_support"

        cumulative += mass

    return "outside_quantile_bin_support"
