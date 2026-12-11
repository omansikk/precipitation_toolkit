"""Analytical sensitivity checks with a known Jacobian."""
from dataclasses import asdict, is_dataclass
import json
from math import exp

import numpy as np

from . import sensitivity as s


def clean(v):
    if is_dataclass(v):
        return clean(asdict(v))

    if isinstance(v, np.ndarray):
        return clean(v.tolist())

    if isinstance(v, np.generic):
        return clean(v.item())

    if isinstance(v, float) and not np.isfinite(v):
        return None

    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}

    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]

    return v


def save(path, data):
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")


def arrays(result):
    return [np.column_stack([c[k] for c in result["columns"]]) for k in ("derivative", "error")]


def analytic(out):
    names = ("log_gain", "log_amplitude", "decay")
    x = (.2, -.1, .3)
    keys = [("toy", str(t), float(t).hex(), "observation", "signal") for t in (1, 2)]
    keys += [("toy", "amplitude", (0.).hex(), "initial", "amplitude")]
    outputs = [s.Output(k, "1") for k in keys]

    def model(p):
        g, a, k = (p[n] for n in names)
        return s.Frame(dict(zip(keys, [("ok", exp(g+a-k*t)) for t in (1, 2)] +
                                [("ok", exp(a))], strict=True)))

    def run(call, upper=(1, 1, 1)):
        return s.finite_difference(call, outputs, names, x, (-1,)*3, upper, (.004, .002, .001))

    r = run(model)
    y1, y2, a = [v for _, v in model(dict(zip(names, x))).readings.values()]
    exact = np.array([[y1,y1,-y1], [y2,y2,-2*y2], [0,a,0]])
    j, err = arrays(r)
    np.testing.assert_allclose(j, exact, rtol=2e-6, atol=1e-10)
    cov = np.array([[.09,.025,0], [.025,.12,0], [0,0,.04]])
    w = s.whiten(cov)
    np.testing.assert_allclose((w @ j).T @ (w @ j), j.T @ np.linalg.solve(cov, j))
    product = s.spectrum(j, err, np.c_[s.whiten(cov[:2,:2]), np.zeros(2)], np.ones(3))
    full = s.spectrum(j, err, w, np.ones(3))
    assert product["rank"] == 2 and full["rank"] == 3
    assert abs(product["weak_vectors"][0] @ (np.array([1,-1,0])/np.sqrt(2))) > .99999

    def broken(p):
        if p[names[0]] > x[0]:
            return s.Frame({}, "solver_failure")

        return s.Frame({keys[0]: model(p).readings[keys[0]], keys[1]: ("unsupported", None)}, "partial")

    failure = run(broken)
    assert s.spectrum(*arrays(failure), w, np.ones(3))["status"] == "incomplete_required_rows"
    one_side = run(model, (.2, 1, 1))
    assert one_side["columns"][0]["stencil"] == "backward"
    np.testing.assert_allclose(arrays(one_side)[0], exact, rtol=2e-6, atol=1e-10)
    save(out/"analytic.json", dict(derivatives=r, exact=exact, covariance=cov, product=product,
                                  full=full, failure=failure, at_bound=one_side))
