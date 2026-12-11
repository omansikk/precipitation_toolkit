"""Parameter override for the configurable schedule and the separate archived schedule path."""
from math import exp, isfinite
from types import MappingProxyType, SimpleNamespace

from precipitation_toolkit.data.native import MESH, Native, Result

NAMES = ("u", "q", "b", "alpha", "beta_g", "beta_b")
LOWER = (-2.5, -6., -.35, 0., 0., 0.)
UPPER = (2.5, .8, 2.65, 1., .75, .75)


def coefficients(x):
    if len(x) != 6 or not all(isfinite(v) and a <= v <= b for v, a, b in
                              zip(x, LOWER, UPPER, strict=True)):
        raise ValueError("Require six finite coordinates within the documented kinetic bounds")

    u, q, b, alpha, beta_g, beta_b = map(float, x)
    return dict(kb=6e11 * exp(u + q / 2),
                kg=1e-9 * exp(u - q / 2),
                birth_diameter=.8e-6 * exp(b),
                alpha=alpha, beta=beta_g), (0., beta_b - beta_g)


class Override(Native):
    def __init__(self, base, parameters, *, mesh=MESH):
        self.engine = base.engine
        self.mesh = mesh
        if set(parameters) != set(NAMES):
            raise ValueError("Require the declared coordinate names")

        self.coordinates = tuple(parameters[k] for k in NAMES)
        kin, delta = coefficients(self.coordinates)
        if self.coordinates == base.archive.coordinates:
            kin, delta = base.archive.kinetics, base.archive.delta

        self.archive = SimpleNamespace(kinetics=MappingProxyType(dict(kin)), delta=delta,
                                       audit=base.archive.audit, module=base.archive.module)

    def _integrate(self, schedule, mesh, *, distribution=False, zero=False):
        if not self.mesh[1] <= self.archive.kinetics["birth_diameter"] * 1e6 <= self.mesh[2]:
            return Result(schedule.run_id, "boundary", "Birth outside mesh", [], {})

        result = super()._integrate(schedule, self.mesh, distribution=distribution, zero=zero)
        result.audit["kinetic_coordinates"] = dict(zip(NAMES, self.coordinates, strict=True))
        return result

    def historical(self, run, *, distribution=False):
        return self.engine.evaluate(run, self.archive.kinetics, self.mesh, "sectional",
                                    distribution=distribution, delta=self.archive.delta)


def audit_ok(result):
    return (result.status == "ok"
            and all(0 <= v <= lim for v,lim in zip(result.audit["native_audit"][:8],
                      [1e-9]*6+[1e-12,1e-9],strict=True))
            and all(0 <= f <= 1e-10 for e in result.events for f in e["escape"].values()))
