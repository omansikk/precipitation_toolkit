"""Observable-only external callable exchange using exact canonical event keys."""
from dataclasses import dataclass
from math import isfinite

from .schema import event_key
from .quality import validate


@dataclass(frozen=True)
class Reading:
    key: tuple
    channel: str
    value: float
    unit: str
    basis: str


def evaluate(model, data, run_id, requests, capabilities, *, provenance):
    if any(i.severity == "error" for i in validate(data)):
        return dict(status="invalid_schema", values=[], missing=[], provenance=provenance)

    run = next((r for r in data["runs"] if r["id"] == run_id), None)
    if run is None:
        return dict(status="invalid_schema", values=[], missing=[], provenance=provenance)

    events = {event_key(e) for e in data["events"] if e["run_id"] == run_id
              and e["time_hex"] and e["time_uncertainty_s"] == ""}
    requested = set(requests)
    if (len(requested) != len(requests) or not requested
            or any(key not in events or c not in capabilities for key, c in requests)):
        return dict(status="unsupported_capability", values=[], missing=list(requests), provenance=provenance)

    readings = {}
    status, reason = "ok", ""
    experiment = dict(run=run, **{t: [r for r in data[t] if r["run_id"] == run_id]
                                  for t in ("initial", "segments", "events")})
    experiment["sources"] = [s for s in data["sources"] if s["id"] in
                             {r["source_id"] for t in ("initial", "segments", "events")
                              for r in experiment[t]} | {run["source_id"]}]
    try:
        for rec in model(experiment, requests):
            identity = rec.key, rec.channel
            if (identity not in requested or identity in readings or not isfinite(rec.value)
                    or (rec.unit, rec.basis) != capabilities[rec.channel]):
                raise ValueError("Unexpected, duplicate or invalid external reading")

            readings[identity] = rec

    except Exception as exc:
        status = "timeout" if isinstance(exc, TimeoutError) else "external_failure"
        reason = f"{type(exc).__name__}: {exc}"

    missing = [k for k in requests if k not in readings]
    if missing and status == "ok":
        status = "partial"

    return dict(status=status, reason=reason, values=list(readings.values()), missing=missing,
                provenance=provenance)
