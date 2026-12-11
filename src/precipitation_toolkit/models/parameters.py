"""Named parameter descriptions and validation."""
from dataclasses import dataclass
from math import isfinite
from enum import Enum


class Role(str, Enum):
    FIXED = "fixed"
    FITTED = "fitted"
    DERIVED = "derived"
    NUISANCE = "nuisance"
    NUMERICAL = "numerical"


class Scope(str, Enum):
    GLOBAL = "global"
    GROUP = "group"
    RUN = "run"


@dataclass(frozen=True)
class Parameter:
    name: str
    unit: str
    owner: str
    role: Role
    scale: float = 1.
    support: tuple[float, float] = (-float("inf"), float("inf"))
    transform: str = "identity"
    prior_measure: str | None = None
    scope: Scope = Scope.GLOBAL
    source: str = ""


def validate(specs, values):
    if set(values) != {p.name for p in specs}:
        raise ValueError("Parameter names differ from model specification")

    for p in specs:
        value = values[p.name]
        if isinstance(value, bool) or not isfinite(value) or not p.support[0] <= value <= p.support[1]:
            raise ValueError(f"{p.name} outside physical support")
