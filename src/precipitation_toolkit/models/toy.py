"""Standalone analytical fed decay with an explicit observation operator."""
from hashlib import file_digest
from math import exp, expm1, isfinite
import sys

from .core import (Audit, CallableModel, Capabilities, Channel, Experiment, Event, Forcing, Key,
                   Mode, Options, Quantity, Reading, Request, Result, Status, digest,
                   execution_audit, preflight, reconcile)
from .parameters import Parameter, Role, validate

SIGNAL = Channel("signal", "mol", "scaled model amount")
SPECS = (Parameter("k", "s^-1", "fed decay", Role.FITTED, support=(0., float("inf"))),
         Parameter("gain", "1", "linear observation", Role.NUISANCE,
                   support=(0., float("inf"))))
CAP = Capabilities({"signal": SIGNAL}, frozenset({"fed_decay"}), frozenset({"piecewise_constant"}),
                   frozenset({"left", "right", "sample"}), True, False, True, False, False,
                   False, True, True, False, Mode.SIMULATION)


def audit(model):
    with open(__file__, "rb") as stream:
        source_hash = file_digest(stream, "sha256").hexdigest()

    return Audit(model, "0.1.0", source_hash, digest(repr(SPECS).encode()),
                 digest(sys.version.encode()))


def states(parameters, experiment, request):
    initial = dict(experiment.initial)
    if (len(experiment.initial) != 1 or "amount" not in initial
            or initial["amount"].unit != "mol" or initial["amount"].basis != "model amount"):
        raise ValueError("Require one initial amount in mol")

    x = initial["amount"].value
    knots = experiment.forcing.knots
    if not knots or knots[0][0] != 0. or not isfinite(x) or x < 0:
        raise ValueError("Require forcing from t=0 and finite nonnegative initial amount")

    if any(not isfinite(t) or u.unit != "mol/s" or u.basis != "model input"
           or not isfinite(u.value) or u.value < 0 for t,u in knots):
        raise ValueError("Invalid forcing knot")

    if any(a[0] >= b[0] for a,b in zip(knots, knots[1:])):
        raise ValueError("Forcing knots must be strictly increasing")

    k = parameters["k"]

    def advance(x, dt, u):
        if k == 0.:
            return x + u*dt

        z = k*dt
        if z == 0.:
            return x + u*dt

        return x*exp(-z) + u*(dt*(-expm1(-z)/z))

    idx, previous = 0, 0.
    output = {}
    events = sorted({key.event for key in request.keys},
                    key=lambda e:(e.time_s,e.order,e.phase,e.sample))
    for event in events:
        while idx+1 < len(knots) and knots[idx+1][0] <= event.time_s:
            boundary = knots[idx+1][0]
            x = advance(x, boundary-previous, knots[idx][1].value)
            idx += 1
            previous = boundary

        x = advance(x, event.time_s-previous, knots[idx][1].value)
        output[event] = Quantity(x, "mol", "model amount")
        previous = event.time_s

    return output


def observe(parameters, history, request):
    return tuple(Reading(key, SIGNAL, parameters["gain"]*history[key.event].value)
                 for key in request.keys)


class FedDecay:
    capabilities = CAP
    states = staticmethod(states)

    def evaluate(self, parameters, experiment, request, options=Options()):
        provenance = audit("fed decay/state")
        status, reason = preflight(CAP, experiment, request, options)
        if status != Status.OK:
            return Result(experiment.run_id, status, provenance, reason=reason)

        try:
            validate(SPECS, parameters)
            history = self.states(parameters, experiment, request)

        except (ValueError, TypeError) as exc:
            return Result(experiment.run_id, Status.INVALID, provenance, reason=str(exc))

        provenance = execution_audit(provenance, parameters, experiment, request, options)
        return reconcile(experiment, request, provenance, observe(parameters, history, request),
                         states=history)


def fixture():
    experiment = Experiment("demo", "fed_decay", Forcing(
        "piecewise_constant", ((0., Quantity(1.7,"mol/s","model input")),
                               (1.3, Quantity(.2,"mol/s","model input")))),
        (("amount", Quantity(2.4,"mol","model amount")),), batch="seeded-demo")
    events = (Event("demo","early",.37,"sample"), Event("demo","switch",1.3,"left"),
              Event("demo","switch",1.3,"right",1), Event("demo","late",2.91,"sample"))
    return {"k":.71,"gain":1.2}, experiment, Request(tuple(Key(e,"signal") for e in events))


def oracle(t):
    """Direct convolution with a constant input and a delayed step."""
    k = .71
    baseline = 2.4*exp(-k*t) + (1.7/k)*(1-exp(-k*t))
    step = (1.5/k)*(1-exp(-k*max(0., t-1.3)))
    return 1.2*(baseline-step)


def opaque():
    from dataclasses import replace
    def researcher_callable(parameters, experiment, request, options):
        return observe(parameters, states(parameters, experiment, request), request)

    return CallableModel(replace(CAP, internal_state=False), researcher_callable,
                         audit("fed decay/opaque"), lambda p: validate(SPECS, p))
