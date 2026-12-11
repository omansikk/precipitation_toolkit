"""Canonical experimental exchange, schema 1.0. All row values serialize as text."""
from dataclasses import dataclass
from math import isfinite
import re

VERSION = "1.0"
RELEASE = "0.2.0"
COMPONENTS = ("Ni", "Mn", "Co", "Na", "sulfate", "ammonia_N")
STATE = tuple(f"{c}_mol" for c in COMPONENTS) + ("liquid_m3", "solvent_kg")
RATES = tuple(f"{c}_s" for c in STATE)
LINK = "source_id locator role"
TABLES = {
    "sources": "id file sha256 description",
    "runs": f"id experiment_id group_id batch_id recipe_id repeat_type reactor regime clock_origin "
            f"ni_fraction mn_fraction co_fraction seed_mass_kg seed_psd_id {LINK}",
    "initial": f"id run_id {' '.join(STATE)} suspension_m3 {LINK}",
    "segments": f"id run_id start_hex stop_hex pH temperature_K {' '.join(RATES)} overflow_m3_s {LINK}",
    "events": f"id run_id sample_id time_hex time_uncertainty_s phase order draw_m3 {LINK}",
    "measurements": f"id event_id channel value unit basis censor loq uncertainty instrument method "
                    f"repeat_type repeat_group dependence preparation filtration temperature_K "
                    f"dispersion optics workup conversion raw {LINK}",
    "psd": f"id measurement_id left right value {LINK}",
}
TABLES = {name: tuple(columns.split()) for name, columns in TABLES.items()}
REQUIRED = {
    "sources": "id file sha256 description",
    "runs": "id experiment_id",
    "initial": "id run_id",
    "segments": "id run_id",
    "events": "id run_id sample_id phase",
    "measurements": "id event_id channel censor repeat_type",
    "psd": "id measurement_id left right value",
}
PHASES = {"initial": 0, "pre_sample": 10, "withdrawal": 20, "diagnostic_cutoff": 30,
          "post_sample": 40, "end": 50, "observation": 60}
ROLES = {"forcing", "assumption", "measurement"}
SCALARS = {"D43", "D32", "DV10", "DV50", "DV90", "GSD", "span"}
METALS = {"Ni", "Mn", "Co"}
MOLAR_MASS = {"Ni": 58.6934, "Mn": 54.938044, "Co": 58.933194, "ammonia_N": 14.0067}
PSD_TOL = 1e-6


@dataclass(frozen=True)
class Issue:
    severity: str
    category: str
    table: str
    row: str
    source: str
    message: str


def row(table, **values):
    extra = values.keys() - set(TABLES[table])
    if extra:
        raise ValueError(f"{table}: unknown columns {sorted(extra)}")

    return {col: "" if values.get(col) is None else str(values.get(col, "")) for col in TABLES[table]}


def empty():
    return {table: [] for table in TABLES}


def number(value):
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", str(value)):
        raise ValueError("Expected an explicit decimal numeric token")

    v = float(value)
    if not isfinite(v):
        raise ValueError("Nonfinite quantity")

    return v


def clock(value):
    v = float.fromhex(value)
    if not isfinite(v) or v < 0 or value != v.hex() or value.startswith("-"):
        raise ValueError("Use canonical nonnegative binary64 hex seconds")

    return v


def event_key(event):
    return (event["run_id"], event["sample_id"], event["time_hex"], event["phase"])


def convert(value, channel, unit, basis, *, liquid_m3=None, solvent_kg=None):
    """Return canonical quantity and unit. Cross-basis conversions need explicit sample data."""
    v = number(value)
    if channel in SCALARS - {"GSD", "span"} and unit in {"m", "um", "nm", "mm"}:
        return v * {"m": 1, "um": 1e-6, "nm": 1e-9, "mm": 1e-3}[unit], "m"

    if channel in {"GSD", "span", "pH"} and unit == "1":
        return v, unit

    if channel in METALS | {"ammonia_N"}:
        if unit == "mol/kg" and basis == "solvent":
            if liquid_m3 is None and solvent_kg is None:
                return v, "mol/kg"

            if liquid_m3 is None or solvent_kg is None or min(number(liquid_m3), number(solvent_kg)) <= 0:
                raise ValueError("Positive liquid volume and solvent mass required")

            return v * number(solvent_kg) / number(liquid_m3), "mol/m3"

        if basis == "liquid" and unit in {"mol/m3", "mol/L", "mg/L", "g/L"}:
            scale = {"mol/m3": 1, "mol/L": 1000, "mg/L": 1/MOLAR_MASS[channel],
                     "g/L": 1000/MOLAR_MASS[channel]}
            return v*scale[unit], "mol/m3"

    if channel in {"solid_mass", "recovered_dry_mass"} and unit in {"g", "kg"} and basis in ({"dry"} if channel == "recovered_dry_mass" else {"dry", "wet"}):
        return v * (0.001 if unit == "g" else 1), "kg"

    if channel in {"solid_loading", "dry_solid_loading", "wet_solid_loading"} and unit in {"kg/m3", "g/L"} and basis in {"slurry", "liquid"}:
        return v, "kg/m3"

    if channel == "solid_composition" and unit == "1" and basis in {"dry_mass_fraction", "dry_mole_fraction"} and v <= 1:
        return v, "1"

    if channel == "SEM" and unit in {"m", "um", "nm", "1"}:
        return v, unit

    raise ValueError(f"Undeclared or incompatible channel/unit/basis: {channel}/{unit}/{basis}")
