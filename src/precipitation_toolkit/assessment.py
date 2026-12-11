"""Assessment of predeclared experimental and model outputs. Model callbacks are selected explicitly in trusted Python code."""
import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
from functools import partial
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from precipitation_toolkit.data.external import evaluate
from precipitation_toolkit.data.io import write_csv
from precipitation_toolkit.data.quality import readiness
from precipitation_toolkit.data.schema import SCALARS, convert, event_key

from precipitation_toolkit.workbook import translate


def json_ready(x):
    if is_dataclass(x):
        return json_ready(asdict(x))

    if isinstance(x, np.ndarray):
        return json_ready(x.tolist())

    if isinstance(x, np.generic):
        return json_ready(x.item())

    if isinstance(x, (list, tuple)):
        return [json_ready(v) for v in x]

    if isinstance(x, dict):
        return {k: json_ready(v) for k, v in x.items()}

    return x if not isinstance(x, float) or isfinite(x) else None


def stage(result, name, status, detail, **extra):
    result["journal"].append(dict(stage=name, status=status, detail=detail, **extra))


def assessor(data, *, mode, notes=(), observations=None, model=None, run_id=None,
             capabilities=None, provenance=None, coordinates=None, request=(), covariance=None,
             covariance_basis=None, point=None, steps=(.04, .02, .01), candidates=(),
             inference=None, exclusion=None, material=None):
    """Assess one explicitly scoped observation panel. Inference and design can also be called directly."""
    from precipitation_toolkit.diagnostics.sensitivity import Frame, Output, finite_difference
    from precipitation_toolkit.design.design import DesignError, from_sensitivity, metrics

    started = perf_counter()
    if mode not in {"data-only", "model-only", "both"}:
        raise ValueError("Unknown assessment mode")

    inventory = readiness(data)
    result = dict(release="0.1.0", mode=mode, journal=[], intake=inventory, input_notes=list(notes),
                  sources=data["sources"], model=provenance, coordinates=coordinates, request=list(request),
                  covariance=covariance, covariance_basis=covariance_basis, point=point, steps=steps,
                  candidates=list(candidates), forward_calls=0,
                  run_id=run_id, forcing={table: [r for r in data[table]
                      if r.get("run_id", r["id"]) == run_id]
                      for table in ("runs", "initial", "segments", "events")})
    try:
        problems = any(i["severity"] == "error" for i in inventory["issues"])
        stage(result, "intake", "invalid_schema" if problems else
              "review_mapping" if notes else "descriptive", "Canonical data consistency and provenance checks",
              table_counts={k: len(v) for k, v in data.items()})
        if material is not None and not problems and not notes:
            from precipitation_toolkit.data.quality import recovered_inventory_check
            try:
                definition = material["assumptions"]
                if not definition:
                    raise ValueError("State matched elemental basis, inventory boundary and uncertainty assumptions")

                check = recovered_inventory_check(**material["inputs"])
                stage(result, "material", "conditional", definition, inputs=material["inputs"], result=check)

            except (TypeError, KeyError, ValueError) as exc:
                stage(result, "material", "invalid_material_assumptions", str(exc))

        if mode == "data-only":
            stage(result, "model", "skipped_no_model", "Descriptive intake and explicitly assumed bounds only")
            return result

        if notes or problems:
            stage(result, "compatibility", "blocked_intake", "Resolve intake errors and mapping issues")
            return result

        if exclusion:
            stage(result, "compatibility", "structurally_excluded", exclusion)
            return result

        if not (callable(model) and provenance and coordinates and capabilities and request and point is not None):
            stage(result, "compatibility", "insufficient_model_contract",
                  "Repeated trusted evaluation, complete exact request and named coordinates are required")
            return result

        if mode == "both":
            obs = {m["id"]: m for m in data["measurements"]}
            ev = {e["id"]: e for e in data["events"]}
            selection = observations or []
            if len(set(selection)) != len(selection) or any(m not in obs for m in selection):
                stage(result, "compatibility", "invalid_observation_declaration", "Resolve predeclared reading IDs")
                return result

            selected = [obs[m] for m in selection]
            keys = [(event_key(ev[m["event_id"]]), m["channel"]) for m in selected]
            if (not selected or keys != list(request) or any(ev[m["event_id"]]["time_uncertainty_s"] or
                    (m["unit"], m["basis"]) != capabilities.get(m["channel"]) for m in selected)):
                stage(result, "compatibility", "observation_key_or_semantics_mismatch",
                      "Declare all ordered exact keys and output unit/basis mappings before evaluation")
                return result

            size_counts = Counter(m["event_id"] for m in selected if m["channel"] in SCALARS | {"PSD"})
            if any(count > 1 for count in size_counts.values()):
                stage(result, "compatibility", "joint_size_lineage_required",
                      "Use one size statistic per event here or declare a joint observation model directly upstream")
                return result

            result["observations"] = selected

        else:
            selected = []

        if covariance is None or covariance_basis not in {"hypothetical", "declared_measurement", "manufactured"}:
            stage(result, "sensitivity", "missing_covariance",
                  "Declare ordered covariance and its origin before weighted assessment")
            return result

        if mode == "model-only" and covariance_basis != "hypothetical":
            stage(result, "sensitivity", "invalid_covariance_basis", "Model-only uses hypothetical covariance")
            return result

        if mode == "both" and covariance_basis == "hypothetical" and inference:
            stage(result, "inference", "invalid_likelihood", "Hypothetical design weights cannot support a fit")
            return result

        try:
            from precipitation_toolkit.diagnostics.sensitivity import whiten
            weight = np.asarray(covariance, dtype=float)
            if weight.shape != (len(request), len(request)):
                raise ValueError("Covariance must cover every ordered request row")

            whiten(weight)

        except (ValueError, np.linalg.LinAlgError) as exc:
            stage(result, "sensitivity", "invalid_covariance", str(exc))
            return result

        def frame(parameters, subset=request):
            result["forward_calls"] += 1
            r = evaluate(partial(model, parameters), data, run_id, subset, capabilities,
                         provenance=provenance)
            return Frame({(v.key, v.channel): ("ok", v.value) for v in r["values"]},
                         r["status"], {k: v for k, v in r.items() if k != "values"})

        initial = frame(point)
        if initial.status != "ok":
            stage(result, "compatibility", initial.status, "Required prediction failed", audit=initial.audit)
            return result

        stage(result, "compatibility", "eligible", "All predeclared exact keys returned in matching units and basis",
              reference_predictions=[initial.readings[k][1] for k in request])
        names = list(coordinates)
        limits = [coordinates[n]["bounds"] for n in names]
        scales = [coordinates[n]["scale"] for n in names]
        if (set(point) != set(names) or not np.isfinite(scales).all() or min(scales) <= 0):
            stage(result, "sensitivity", "invalid_coordinates", "Require one positive scale per declared coordinate")
            return result

        try:
            record = finite_difference(frame, [Output(k, capabilities[k[1]][0]) for k in request],
                                       names, [point[n] for n in names], *zip(*limits), steps)
            result["sensitivity"] = record
            if any(s != "step_stable" for c in record["columns"] for s in c["row_status"]):
                raise DesignError("unresolved_derivatives", "Review Finite difference stencil and numerical resolution")

            local = from_sensitivity(record, weight, scales)

        except (ValueError, np.linalg.LinAlgError) as exc:
            stage(result, "sensitivity", getattr(exc, "status", "numerical_failure"), str(exc))
            return result

        result["local_spectrum"] = local
        stage(result, "sensitivity", "conditional", "Rank at the declared point and numerical resolution",
              rank=local["rank"], coordinates=len(names))
        if mode == "model-only":
            stage(result, "inference", "skipped_no_observations", "Hypothetical design only")

        elif inference is None:
            stage(result, "inference", "skipped_not_requested", "Declare a normalized likelihood and bounded prior")

        elif local["rank"] != len(names):
            stage(result, "inference", "unresolved_coordinates", "Review weak directions without fixing them as known")
            return result

        else:
            try:
                result["inference"] = fit_linear_external(data, selected, request, capabilities, coordinates,
                                                          point, weight, inference, frame)
                worked = result["inference"]["accepted"]
                stage(result, "inference", "conditional_map" if worked else "nonconvergence",
                      "Normalized Gaussian and bounded prior; inspect optimizer records")
                if not worked:
                    return result

            except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
                stage(result, "inference", "invalid_likelihood", str(exc))
                return result

        if candidates:
            # Design examples compare at one common point with the same declared covariance.
            scores = []
            for item in candidates:
                indices = item["indices"]
                if not isinstance(item["cost"], (float, int)) or not isfinite(item["cost"]) or item["cost"] < 0:
                    stage(result, "design", "invalid_candidate", "Candidate must have an explicit nonnegative cost")
                    return result

                if len(set(indices)) != len(indices) or min(indices, default=-1) < 0 or max(indices) >= len(request):
                    stage(result, "design", "invalid_candidate", "Candidate must reference unique declared rows")
                    return result

                prospective = dict(record, outputs=[record["outputs"][i] for i in indices],
                    evaluations=[dict(r, row_status=[r["row_status"][i] for i in indices])
                                 for r in record["evaluations"]],
                    columns=[dict(c, **{k: np.asarray(c[k])[indices] for k in ("derivative", "error")})
                             for c in record["columns"]])
                cand = from_sensitivity(prospective, weight[np.ix_(indices, indices)], scales)
                score = metrics(cand["matrix"], error=cand["threshold"], prior_factor=np.eye(len(names)),
                                targets={n: np.eye(len(names))[i] for i, n in enumerate(names)})
                scores.append(dict(label=item["label"], cost=item["cost"], indices=indices,
                                   rank=cand["rank"], regularized_D=score["D"], scaled_variances=score["c"]))

            result["design"] = scores
            stage(result, "design", "conditional", "Candidate cost and information under a unit scaled prior precision")

        else:
            stage(result, "design", "skipped_not_requested", "Candidate schedule, covariance and costs need declaration")

        return result

    finally:
        result["elapsed_s"] = perf_counter() - started


def fit_linear_external(data, obs, request, capabilities, coordinates, point, covariance, spec, frame):
    """Bounded scalar-channel observed Gaussian MAP bridge. Other targets use the inference API."""
    from precipitation_toolkit.models.core import Audit, CallableModel, Capabilities, Channel, Event, Experiment, Forcing, Key, Mode, Reading
    from precipitation_toolkit.inference.inference import Coordinate, Problem, optimize, truncated
    from precipitation_toolkit.inference.measurement import Gaussian, Likelihood, Observation

    if spec.get("kind") != "bounded_gaussian_map" or any(m["censor"] != "observed" for m in obs):
        raise ValueError("Use the inference API for censoring, PSD contrasts or a different likelihood")

    if len({k[1] for k in request}) != 1 or request[0][1] not in {"D43", "D32", "GSD", "DV10", "DV50", "DV90"}:
        raise ValueError("Compact MAP assessment accepts one scalar size channel")

    prior = spec["prior"]
    if (set(prior) != set(coordinates) or any(not isfinite(p["center"]) or not isfinite(p["sd"]) or p["sd"] <= 0
                                               for p in prior.values())):
        raise ValueError("Declare finite prior centers and positive scales for all coordinates")

    rid = request[0][0][0]
    run = next(r for r in data["runs"] if r["id"] == rid)
    ch = request[0][1]
    channel = Channel(ch, *capabilities[ch])
    exp = Experiment(rid, "external_model", Forcing("canonical_experiment"), batch=run["batch_id"])
    declared = Capabilities({ch: channel}, frozenset({exp.kind}), frozenset({exp.forcing.kind}),
                           frozenset(k[0][3] for k in request), True, False, True, False, False, False,
                           True, False, False, Mode.SIMULATION)

    failures = []

    def call(parameters, experiment, req, options):
        prediction = frame(parameters)
        if prediction.status != "ok":
            failures.append(prediction.audit)
            raise ValueError(prediction.status)

        return [Reading(k, channel, prediction.readings[(k.event.archived, k.channel)][1]) for k in req.keys]

    model = CallableModel(declared, call, Audit("External callable", spec["model_version"], "", "", ""), lambda p: None)
    if not exp.batch:
        raise ValueError("Require physical batch ID for the declared covariance block")

    rows = [Observation(m["id"], Key(Event(k[0], k[1], float.fromhex(k[2]), k[3]), ch),
                        channel, float(m["value"]), exp.batch, m["repeat_group"] or m["event_id"],
                        m["source_id"] + " " + m["locator"]) for m, (k, _) in zip(obs, request, strict=True)]
    likelihood = Likelihood(model, [exp], [Gaussian(rows, covariance, measure="physical",
                          covariance_basis=spec["covariance_units_squared"])],
                          independence="One declared joint block")
    params = [Coordinate(n, *c["bounds"], scale=c["scale"]) for n, c in coordinates.items()]

    def log_prior(p):
        return sum(truncated(p[c.name], c.low, c.high, prior[c.name]["sd"], prior[c.name]["center"])
                   for c in params)

    objective = Problem(params, likelihood.evaluate, log_prior)
    fits = optimize(objective, [list(point[n] for n in coordinates), spec["second_start"]],
                    posterior=True, max_evaluations=spec.get("maximum_evaluations", 150))
    accepted = (all(x["success"] for x in fits) and
                np.allclose(fits[0]["x"], fits[1]["x"], rtol=1e-4, atol=1e-5) and
                np.isclose(fits[0]["score"], fits[1]["score"], rtol=1e-6, atol=1e-7))
    return dict(starts=fits, accepted=bool(accepted), target_evaluations=objective.calls, failures=objective.failures,
                forward_failures=failures, specification=spec)


def compact_bounds(data, birth_um, assumption):
    """Exact source events only, with an explicit same-population assumption."""
    from precipitation_toolkit.diagnostics.structure import bound
    if not assumption:
        raise ValueError("Declare compatible compact-volume optics and lower support assumptions")

    matches = {}
    events = {e["id"]: e for e in data["events"]}
    for m in data["measurements"]:
        if m["channel"] in {"D43", "GSD"} and m["basis"] in {"volume", "published_volume"} and m["censor"] == "observed":
            matches.setdefault(m["event_id"], {}).setdefault(m["channel"], []).append(m)

    pairs, gaps = [], []
    for eid, ms in matches.items():
        event = events[eid]
        if not event["time_hex"] or event["time_uncertainty_s"] or any(len(ms.get(ch, [])) != 1 for ch in ("D43", "GSD")):
            gaps.append(eid)
            continue

        d, w = [ms[ch][0] for ch in ("D43", "GSD")]
        meter, _ = convert(d["value"], "D43", d["unit"], d["basis"])
        pairs.append(dict(key=event_key(event), measurement_ids=[d["id"], w["id"]],
                          tokens=[d["value"], w["value"]],
                          checks=[bound(meter*1e6, float(w["value"]), birth_um, t) for t in (0., .05)]))

    return dict(assumptions=assumption, tested_birth_um=birth_um, allowances=[0., .05],
                records=pairs, unpaired_or_ambiguous=gaps,
                excluded=[sum(r["checks"][i][1] != "not_excluded" for r in pairs) for i in (0, 1)],
                ceiling_um=[min((r["checks"][i][0] for r in pairs), default=None) for i in (0, 1)])


def emit(result, name, out, narrative=""):
    (out / f"{name}.json").write_text(json.dumps(json_ready(result), indent=2, allow_nan=False) + "\n")
    lines = [f"# {name.replace('_', ' ').capitalize()}", "", narrative, "",
             "| Stage | Status | Decision |", "|---|---|---|"]
    lines += [f"| {x['stage']} | {x['status']} | {x['detail'].replace('|', '/').replace(chr(10), ' ')} |"
              for x in result["journal"]]
    lines += ["", f"Assessment wall time {result['elapsed_s']:.4f} s. Forward exchange attempts "
              f"{result['forward_calls']}. See the sibling JSON for exact inputs and the audit journal.", ""]
    (out / f"{name}.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        data, notes = translate(args.workbook, args.out / "custody")

    except (OSError, ValueError) as exc:
        result = dict(mode="data-only", forward_calls=0, elapsed_s=0., journal=[])
        stage(result, "intake", "invalid_workbook", str(exc))
        emit(result, "intake", args.out)
        raise SystemExit(2) from None

    write_csv(data, args.out / "canonical")
    emit(assessor(data, mode="data-only", notes=notes), "intake", args.out)


if __name__ == "__main__":
    main()
