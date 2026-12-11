"""Translate literal ordinary-unit intake into canonical records. Original tokens live in custody."""
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

from precipitation_toolkit.data.adapters import mapped_import
from precipitation_toolkit.data.io import preserve, sheet_rows
from precipitation_toolkit.data.schema import PHASES, COMPONENTS, convert, empty, number, row

HEADERS = {
    "Runs": "run batch repeat reactor regime clock_origin Ni_fraction Mn_fraction Co_fraction seed_g",
    "Samples": "run sample time time_unit phase time_status uncertainty_s draw draw_unit draw_status",
    "Assays": ("run sample phase reading channel value unit basis censor loq uncertainty instrument method "
               "repeat_type repeat_group dependence preparation filtration temperature_C dispersion optics workup"),
    "Charge": "run quantity value unit status",
    "Intervals": "run interval start stop time_unit pH temperature temperature_unit status",
    "Delivered": "run interval quantity value unit stock stock_unit flow flow_unit status",
    "Exports": "file sheet kind run sample phase mapping_json",
}
TIME = {"s": 1, "min": 60, "h": 3600}
VOLUME = {"mL": Fraction("0.000001"), "L": Fraction("0.001"), "m3": 1}
MASS = {"g": Fraction("0.001"), "kg": 1}
STATUS = {"actual", "nominal", "planned", "assumed"}
QUANTITIES = {c: (c + "_mol", {"mol": 1, "mmol": Fraction("0.001")}) for c in COMPONENTS}
QUANTITIES |= {"liquid": ("liquid_m3", VOLUME), "solvent": ("solvent_kg", MASS),
               "suspension": ("suspension_m3", VOLUME)}
PHYSICAL = {"liquid": ("liquid_m3_s", VOLUME), "solvent": ("solvent_kg_s", MASS),
            "overflow": ("overflow_m3_s", VOLUME)}
RATES = {c: (c + "_mol_s", QUANTITIES[c][1]) for c in COMPONENTS} | PHYSICAL


def exact(value):
    number(value)
    return Fraction(Decimal(value))


def quantity(value, unit, scales):
    return exact(value) * scales[unit]


def time_hex(token, unit):
    if not token:
        return ""

    t = quantity(token, unit, TIME)
    if t < 0:
        raise ValueError("Clock must be nonnegative")

    return float(t).hex()


def identifier(*parts):
    if any(not p for p in parts):
        raise ValueError("Missing identity component")

    return "/".join(quote(p, safe="") for p in parts)


def translate(book, custody):
    book = Path(book)
    data = empty()
    sha = preserve(book, custody)
    src = "sha256:" + sha
    data["sources"].append(row("sources", id=src, file=book.name, sha256=sha,
                               description="Ordinary-unit workbook"))
    notes, events, charge, segs = [], {}, {}, {}

    def add(table, values, location, role):
        target = row(table, **values, source_id=src, locator=location, role=role)
        data[table].append(target)
        return target

    def warn(location, detail):
        notes.append(dict(locator=location, status="unresolved_mapping", detail=detail))

    def status(value, location):
        if value not in STATUS:
            warn(location, "Declare actual, nominal, planned or assumed")

        return "forcing" if value == "actual" else "assumption"

    def combined(table, cache, key, values, location, role):
        if key in cache:
            item = cache[key]
            if any(item[k] for k in values if k not in ("id", "run_id")):
                raise ValueError("Duplicate forcing quantity. Resolve provenance before selecting a value")

            item.update({k: str(v) for k, v in values.items()})
            if role != "forcing":
                item["role"] = "assumption"

            item["locator"] += "; " + location

        else:
            cache[key] = add(table, values, location, role)

    for tab, header in HEADERS.items():
        fields = header.split()
        contents = sheet_rows(book, tab)
        if not contents or contents[0][:len(fields)] != fields:
            raise ValueError(f"{tab}: expected ordinary-unit workbook column headings")

        for index, values in enumerate(contents[1:], 2):
            if not any(values):
                continue

            loc = f"{tab}!row {index}"
            m = dict(zip(fields, values[:len(fields)], strict=True))
            run = m["run"]
            try:
                if tab != "Exports":
                    identifier(run)

                if tab == "Runs":
                    add("runs", dict(id=run, experiment_id=run, batch_id=m["batch"],
                                     repeat_type=m["repeat"], reactor=m["reactor"], regime=m["regime"],
                                     clock_origin=m["clock_origin"], ni_fraction=m["Ni_fraction"],
                                     mn_fraction=m["Mn_fraction"], co_fraction=m["Co_fraction"],
                                     seed_mass_kg=float(exact(m["seed_g"])/1000) if m["seed_g"] else ""),
                        loc, "assumption")

                elif tab == "Samples":
                    address = run, m["sample"], m["phase"]
                    eid = identifier(*address)
                    if address in events:
                        raise ValueError("Ambiguous run/sample/phase. Use distinct sample labels")

                    phase = m["phase"]
                    t = time_hex(m["time"], m["time_unit"])
                    role = status(m["time_status"], loc)
                    uncert = m["uncertainty_s"]
                    if role != "forcing" and not uncert and t:
                        warn(loc, "Non-actual clock retained in source; exact model join disabled pending analyst review")
                        t = ""

                    draw = ""
                    if m["draw"]:
                        if phase != "withdrawal":
                            raise ValueError("Use a withdrawal row for draw volume")

                        if status(m["draw_status"], loc) == "forcing":
                            draw = float(quantity(m["draw"], m["draw_unit"], VOLUME))

                        else:
                            warn(loc, "Non-actual draw retained in source; separate declared forcing scenario required")

                    events[address] = eid
                    add("events", dict(id=eid, run_id=run, sample_id=m["sample"], phase=phase,
                                       time_hex=t, time_uncertainty_s=uncert, order=PHASES[phase], draw_m3=draw),
                        loc, role)

                elif tab == "Assays":
                    eid = events[run, m["sample"], m["phase"]]
                    reading = identifier(eid, m["reading"])
                    v = {k: v for k, v in m.items() if k not in
                         {"run", "sample", "phase", "reading", "temperature_C"}}
                    if not v["censor"]:
                        v["censor"] = "observed" if v["value"] or v["channel"] == "PSD" else "missing"

                    v["repeat_type"] = v["repeat_type"] or "unknown"
                    token = v["value"] or v["loq"]
                    if token:
                        try:
                            converted, unit = convert(token, v["channel"], v["unit"], v["basis"])
                            v["conversion"] = f"unit conversion({token}) = {converted!r} {unit}; source scale retained"

                        except ValueError as exc:
                            warn(loc, str(exc))

                    temp = float(exact(m["temperature_C"]) + Fraction("273.15")) if m["temperature_C"] else ""
                    add("measurements", v | dict(id=reading, event_id=eid, temperature_K=temp,
                                                  raw=json.dumps(m, ensure_ascii=False)), loc, "measurement")

                elif tab == "Charge":
                    field, units = QUANTITIES[m["quantity"]]
                    combined("initial", charge, run, dict(id=identifier(run, "charge"), run_id=run,
                             **{field: float(quantity(m["value"], m["unit"], units))}), loc, status(m["status"], loc))

                elif tab == "Intervals":
                    key = identifier(run, m["interval"])
                    if key in segs:
                        raise ValueError("Duplicate interval")

                    t = exact(m["temperature"]) + {"C": Fraction("273.15"), "K": 0}[m["temperature_unit"]] if m["temperature"] else ""
                    segs[key] = add("segments", dict(id=key, run_id=run,
                                    start_hex=time_hex(m["start"], m["time_unit"]),
                                    stop_hex=time_hex(m["stop"], m["time_unit"]),
                                    pH=m["pH"], temperature_K=float(t) if t != "" else ""),
                                    loc, status(m["status"], loc))

                elif tab == "Delivered":
                    key = identifier(run, m["interval"])
                    field, units = RATES[m["quantity"]]
                    if m["value"]:
                        if m["stock"] or m["flow"]:
                            raise ValueError("Choose direct total rate or stock × flow")

                        numerator, denominator = m["unit"].rsplit("/", 1)
                        rate = quantity(m["value"], numerator, units) / TIME[denominator]

                    else:
                        if m["quantity"] not in COMPONENTS:
                            raise ValueError("Stock × flow applies to formal solute delivery")

                        concentration = quantity(m["stock"], m["stock_unit"], {"mol/L": 1000, "mmol/L": 1})
                        volume, duration = m["flow_unit"].rsplit("/", 1)
                        rate = concentration * quantity(m["flow"], volume, VOLUME) / TIME[duration]

                    combined("segments", segs, key, {field: float(rate)}, loc, status(m["status"], loc))

                elif tab == "Exports":
                    relative = Path(m["file"])
                    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                        raise ValueError("Use a filename relative to the workbook folder")

                    raw_path = book.parent / relative
                    if not raw_path.resolve().is_relative_to(book.parent.resolve()):
                        raise ValueError("Export must be inside the workbook folder")

                    raw_sha = preserve(raw_path, custody)
                    raw_id = "sha256:" + raw_sha
                    if not any(s["id"] == raw_id for s in data["sources"]):
                        data["sources"].append(row("sources", id=raw_id, file=raw_path.name,
                                                   sha256=raw_sha, description="Original export or metadata"))

                    if not m["mapping_json"]:
                        warn(loc, "Original preserved; agree the export mapping or metadata use with the analyst")
                        continue

                    eid = events[run, m["sample"], m["phase"]]
                    spec = json.loads(m["mapping_json"])
                    columns = spec["columns"]
                    constants = spec.get("constants", {})
                    if "event_id" in columns or "event_id" in constants:
                        raise ValueError("The workbook sample identifies the canonical event")

                    source, measurements, bins = mapped_import(
                        raw_path, kind=m["kind"], columns=columns,
                        constants=constants | {"event_id": eid}, custody=custody,
                        sheet=m["sheet"] or None, delimiter=spec.get("delimiter", ","),
                        decimal=spec.get("decimal", "."))
                    if not any(s["id"] == source["id"] for s in data["sources"]):
                        data["sources"].append(source)

                    ids = {x["id"]: identifier(eid, m["file"], x["id"]) for x in measurements}
                    for rec in measurements:
                        rec["id"] = ids[rec["id"]]

                    for rec in bins:
                        rec["measurement_id"] = ids[rec["measurement_id"]]
                        rec["id"] = identifier(rec["measurement_id"], rec["id"])

                    data["measurements"].extend(measurements)
                    data["psd"].extend(bins)

            except (KeyError, ValueError, OSError, ArithmeticError, TypeError, AttributeError) as exc:
                warn(loc, f"{type(exc).__name__}: {exc}")

    return data, notes
