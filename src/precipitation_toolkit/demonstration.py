"""Reproduce the intake, model and combined examples and explicit stop decisions."""
import csv
from copy import deepcopy
from functools import partial
import json
from math import nextafter, inf
from pathlib import Path
from time import perf_counter

import numpy as np

from precipitation_toolkit.data.external import evaluate
from precipitation_toolkit.data.io import digest, read_csv, write_csv
from precipitation_toolkit.data.native import Native
from precipitation_toolkit.data.schema import event_key
from precipitation_toolkit.diagnostics.native import audit_ok
from precipitation_toolkit.diagnostics.native import NAMES, Override

from precipitation_toolkit.example_model import CAPABILITIES, COORDINATES, PROVENANCE, VERSION, predict
from precipitation_toolkit.workbook import time_hex, translate
from precipitation_toolkit.assessment import assessor, compact_bounds, emit, stage

ASSUMPTIONS = ("Volume-weighted compact-equivalent particles with fixed positive birth size, no smaller seed, "
               "nonnegative translation, and no removal or process creating sub-birth particles. "
               "Accept published D43 and GSD as same-population estimates under this conditional optical map.")
PACKAGE = Path(__file__).resolve().parent
ASSETS = PACKAGE / "_assets"
SYN = (-.5, -4.5, 1.2, .6, .3, .45)


def load(path):
    return json.loads(path.read_text())


def archived_data(out):
    original = ASSETS / "published/clenahan"
    data = read_csv(original)
    write_csv(data, out / "published_roundtrip")
    assert read_csv(out / "published_roundtrip") == data
    result = assessor(data, mode="data-only")
    result["archive"] = dict(path="published/clenahan",
                             canonical_files={p.name: digest(p) for p in sorted(original.iterdir()) if p.is_file()})
    evidence = ASSETS / "evidence"
    summary = load(evidence / "published_audit.json")
    bounds = compact_bounds(data, summary["reference_birth_um"], ASSUMPTIONS)
    result["conditional_structure"] = bounds
    stage(result, "structure", "conditional", "Necessary compact lower-support test, independently recomputed")
    obs = {m["id"]: m for m in data["measurements"]}
    ev = {e["id"]: e for e in data["events"]}
    with (evidence / "paired_observations.csv").open(newline="") as stream:
        paired = list(csv.DictReader(stream))

    assert len(paired) == 180
    for p in paired:
        m = obs[p["measurement_id"]]
        e = ev[m["event_id"]]
        assert (e["id"],e["run_id"],e["sample_id"],e["time_hex"],e["phase"],m["value"],m["unit"]) == (
            p["event_id"],p["run"],p["sample"],p["time_hex"],p["phase"],p["published_token"],p["unit"])

    assert len(bounds["records"]) == 90 and bounds["excluded"] == [24,18]
    assert all(abs(a - b["birth_ceiling_um"]) < 1e-12 for a,b in zip(bounds["ceiling_um"],summary["bounds"]))
    ends = [event_key(e) for e in data["events"] if e["phase"] == "end" and float.fromhex(e["time_hex"]) > 86400]
    assert {e[0] for e in ends} == {"10.4_0.9","10.7_0.3"}
    result["historical_end_over_24h"] = ends
    result["published_audit_reused"] = {name: digest(evidence / name) for name in
                                       ("published_audit.json", "paired_observations.csv", "kumar_table_check.csv")}
    emit(result, "data_only", out, "Published Clenahan observations, exposed development benchmark. "
         "The example checks the canonical CSV round-trip, 180 observation tokens and the conditional compact-size bound. "
         "The 15 × 6 event panel gives a necessary 2.80 µm ceiling and excludes the 7.794 µm reference support "
         "at 24 events (18 with ±0.05 log allowance). Neither a material-capacity test nor a likelihood "
         "is supported by these records. The published data audit records six nominal yields above 100%, unknown actual "
         "deliveries/draws and covariance, no raw bins, and a 1.5 M recipe stock dose discrepancy "
         "(5 M × 0.25 L gives 1.25 mol versus 1.5 mol reported). No physical mechanism is identified. "
         "See the user guide for the source and benchmark assumptions.")
    return data


def run(out, *, skip_native=False):
    started = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    data, notes = translate(ASSETS / "examples/Intake_synthetic.xlsx", out / "custody")
    assert not notes, notes
    assert translate(ASSETS / "examples/Intake_blank.xlsx", out / "custody")[0]["runs"] == []
    write_csv(data, out / "canonical_synthetic")
    assert read_csv(out / "canonical_synthetic") == data
    measures = {m["id"]: m for m in data["measurements"]}
    ev = {e["id"]: e for e in data["events"]}
    assert len(data["psd"]) == 2 and data["psd"][0]["value"] == "25.00"
    assert time_hex("1.0", "h") == time_hex("60","min") == time_hex("3600","s")
    assert time_hex("3600.000000000001","s") != time_hex("1","h")
    sample = [e for e in data["events"] if e["sample_id"] == "S2"]
    assert len({e["time_hex"] for e in sample}) == 1 and len({event_key(e) for e in sample}) == 3
    assert {m["censor"] for m in measures.values()} == {"observed","below_loq","missing"}
    assert any(m["value"] == "0" and m["censor"] == "observed" for m in measures.values())
    assert len([m for m in measures.values() if m["repeat_type"] == "technical"]) == 2

    historical = archived_data(out)
    opts = dict(model=predict, capabilities=CAPABILITIES,
                provenance=PROVENANCE | {"source_sha256": digest(PACKAGE / "example_model.py")},
                coordinates=COORDINATES, run_id="Line A", point={"a":6., "b":.75})
    rows = [m for m in measures.values() if ev[m["event_id"]]["run_id"] == opts["run_id"]]
    request = [(event_key(ev[m["event_id"]]), m["channel"]) for m in rows]
    covariance = [[.04,.01,.01],[.01,.04,.01],[.01,.01,.04]]
    candidates = [dict(label="One early observation", indices=[0], cost=1),
                  dict(label="Two closer clocks", indices=[0,1], cost=2),
                  dict(label="Two separated clocks", indices=[0,2], cost=2),
                  dict(label="All three clocks", indices=[0,1,2], cost=3)]
    design_data = deepcopy(data)
    for table in ("runs","initial","segments","events"):
        design_data[table] = [r for r in data[table] if r.get("run_id",r["id"]) == opts["run_id"]]

    design_data["measurements"], design_data["psd"] = [], []
    design_data["sources"] = [s for s in data["sources"] if s["id"] == design_data["runs"][0]["source_id"]]
    model_only = assessor(design_data, mode="model-only", request=request, covariance=covariance,
                          covariance_basis="hypothetical", candidates=candidates, **opts)
    assert model_only["local_spectrum"]["rank"] == 2
    assert model_only["design"][0]["rank"] == 1
    assert model_only["design"][2]["scaled_variances"]["b"] < model_only["design"][1]["scaled_variances"]["b"]
    emit(model_only, "model_only", out, "Independent analytical callable. Hypothetical 0.5, 1.5 and 3.5 h "
         "samples, covariance in µm² (0.04 diagonal and 0.01 off-diagonal), scaled prior precision I and "
         "one cost unit per sample. One clock leaves a parameter direction unresolved. At cost 2 the "
         "separated clocks reduce the regularized scaled slope variance from 0.19125 to 0.02581. "
         "A third clock gives 0.02494 at cost 3. No observations enter this calculation.")

    both = assessor(data, mode="both", request=request, covariance=covariance, covariance_basis="manufactured",
                    observations=[m["id"] for m in rows], candidates=candidates, **opts,
                    inference=dict(kind="bounded_gaussian_map", prior={"a":dict(center=6.,sd=2.),
                    "b":dict(center=.75,sd=.5)}, model_version=VERSION, second_start=[7.5,.3],
                    covariance_units_squared="square micrometers on physical D43"))
    assert both["inference"]["starts"][0]["success"], both["journal"]
    assert both["inference"]["starts"][1]["success"], both["journal"]
    assert abs(both["inference"]["starts"][0]["x"][1] - both["inference"]["starts"][1]["x"][1]) < 1e-4
    design_matrix = np.column_stack((np.ones(len(request)), [float.fromhex(k[0][2])/3600 for k in request]))
    precision = np.diag([.25,4.])
    weighted = np.linalg.solve(covariance, design_matrix)
    oracle = np.linalg.solve(precision + design_matrix.T @ weighted,
                             precision @ [6.,.75] + weighted.T @ [float(m["value"]) for m in rows])
    np.testing.assert_allclose(both["inference"]["starts"][0]["x"], oracle, atol=1e-5, rtol=0)
    both["inference"]["analytic_map_oracle"] = oracle.tolist()
    records = ("conditional_birth_inference.json", "native_design_scores.json", "synthetic_recovery.json")
    both["recorded_benchmarks"] = {name: digest(ASSETS / "evidence" / name) for name in records}
    emit(both, "both", out, "Manufactured D43 readings, ordinary workbook → canonical records → exact-key external "
         "predictions → sensitivity → bounded Gaussian MAP → local candidate scoring. This is a new, small "
         "analytical replay. The MAP intercept and slope are 6.03072 µm and 0.73407 µm/h, with two-start "
         "agreement and an independent linear Gaussian mode check. The linked native conditional b "
         "posterior mean is 1.25547 and central 90% interval [1.18919, 1.31917] at prior scale 0.1, "
         "with five fixed coordinates. native "
         "candidate ranking is at its own synthetic reference, and the nonlinear recovery uses eight "
         "paired datasets at one truth. These three benchmark files are identified by their SHA-256 digests and retain their original scope.")

    missing_cov = assessor(data, mode="both", request=request, observations=[m["id"] for m in rows], **opts)
    assert missing_cov["journal"][-1]["status"] == "missing_covariance" and missing_cov["forward_calls"] == 0
    failed_key = (request[0][0][:2] + (nextafter(float.fromhex(request[0][0][2]), inf).hex(),)
                  + request[0][0][3:], "D43")
    wrong = evaluate(partial(predict,opts["point"]),data,"Line A",[failed_key],CAPABILITIES,provenance=PROVENANCE)
    assert wrong["status"] == "unsupported_capability"
    mismatched = evaluate(lambda e,r: predict(opts["point"],e,[failed_key]), data,"Line A",request,
                          CAPABILITIES,provenance=PROVENANCE)
    assert mismatched["status"] == "external_failure"
    incomplete = evaluate(lambda e,r: predict(opts["point"],e,r[:1]), data,"Line A",request,
                          CAPABILITIES,provenance=PROVENANCE)
    assert incomplete["status"] == "partial" and len(incomplete["missing"]) == 2
    invalid_params = evaluate(partial(predict,dict(a=20,b=1)),data,"Line A",request,
                              CAPABILITIES,provenance=PROVENANCE)
    assert invalid_params["status"] == "external_failure"
    invalid_cov = assessor(data, mode="both", request=request, observations=[m["id"] for m in rows],
                           covariance=[[0]*3]*3, covariance_basis="manufactured", **opts)
    assert invalid_cov["journal"][-1]["status"] == "invalid_covariance"
    excluded = assessor(historical,mode="both", exclusion="Fixed compact reference birth excluded at 24/90 events")
    assert excluded["journal"][-1]["status"] == "structurally_excluded"
    missing_cov["other_blocked_examples"] = dict(adjacent_clock=wrong, mismatched_return=mismatched,
        partial=incomplete, invalid_parameters=invalid_params, invalid_covariance=invalid_cov["journal"][-1],
        reference=excluded["journal"][-1])
    emit(missing_cov,"blocked_inference",out,"Missing covariance blocks the combined inference request "
         "before evaluation. A neighboring representable clock, wrong returned key, invalid parameters, "
         "partial predictions and a structurally excluded fixed reference also yield explicit stop records.")

    if not skip_native:
        base = Native()
        native = []
        point = dict(zip(NAMES, SYN, strict=True))
        for coordinates in (point, point | {"b":1.25}):
            tick = perf_counter()
            r = Override(base,coordinates).evaluate(data,"Lab A",distribution=True,channels=["D43","GSD","Ni_dissolved_mol","solid_mass_kg"])
            assert audit_ok(r), (r.status,r.reason)
            native.append(dict(status=r.status, elapsed_s=perf_counter()-tick, audit=r.audit,
                               events=[{k:v for k,v in e.items() if k != "atoms"} |
                               {"atom_count":len(e.get("atoms",{}).get("diameter_m",[]))} for e in r.events]))

        assert [e["key"] for e in native[0]["events"]] == [e["key"] for e in native[1]["events"]]
        assert native[0]["events"][-1]["values"]["D43"] != native[1]["events"][-1]["values"]["D43"]
        unsupported = deepcopy(data)
        unsupported["runs"][0]["regime"] = "continuous"
        stop = Override(base,point).evaluate(unsupported,"Lab A")
        assert stop.status == "unsupported_capability"
        (out/"native_example.json").write_text(json.dumps(dict(synthetic=True, actual_solver_calls=2,
            unsupported_schedule=stop.reason, evaluations=native),indent=2,allow_nan=False)+"\n")

    (out/"execution.json").write_text(json.dumps(dict(wall_s=perf_counter()-started,
        assessment_forward_exchange_attempts=model_only["forward_calls"]+both["forward_calls"],
        external_negative_exchange_checks=4, native_solver_calls=0 if skip_native else 2, native_rejected_preflights=0 if skip_native else 1),indent=2)+"\n")


