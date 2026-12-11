"""Compact-model coordinates and priors. No statistical code depends on this module."""
from math import exp, isfinite, log

from .parameters import Parameter, Role
from .targets import Target, normal, truncated_normal
from .core import Status

SCALES = (6e11, 1e-9, 8e-7)
COORDINATES = ("u", "q", "b", "alpha", "beta_g", "beta_b")
SOURCE = "native/kinetics.json"
REFERENCE_PARAMETERS = (
    Parameter("kb", "s^-1 m^-3", "reference kinetics", Role.FIXED, SCALES[0], (0., float("inf")),
              "kb* exp(u+q/2)", source=SOURCE),
    Parameter("kg", "m/s", "reference kinetics", Role.FIXED, SCALES[1], (0., float("inf")),
              "kg* exp(u-q/2)", source=SOURCE),
    Parameter("birth_diameter", "m", "reference kinetics", Role.FIXED, SCALES[2], (0., float("inf")),
              "db* exp(b)", source=SOURCE),
    Parameter("alpha", "1", "reference kinetics", Role.FIXED, support=(0., 1.), source=SOURCE),
    Parameter("beta_g", "1", "reference kinetics", Role.FIXED, support=(0., .75), source=SOURCE),
    Parameter("beta_b", "1", "reference kinetics", Role.FIXED, support=(0., .75), source=SOURCE),
    Parameter("p", "1", "reference kinetics", Role.FIXED, support=(1., 1.), source=SOURCE),
)
SIGMA = Parameter("log_sigma", "1", "iid log residual", Role.NUISANCE,
                  transform="sigma=exp(log_sigma)", prior_measure="d log_sigma",
                  source="Gaussian log-scale prior")


def decode(u, q, b):
    return tuple(s * exp(x) for s, x in zip(SCALES, (u+q/2, u-q/2, b), strict=True))


def encode(kb, kg, birth):
    lb, lg, b = (log(v/s) for v,s in zip((kb, kg, birth), SCALES, strict=True))
    return (lb+lg)/2, lb-lg, b


def log_physical_jacobian(u, q, b):
    return sum(map(log, decode(u, q, b)))


def coordinate_prior(config, revision, coordinates, *, delta_width=.20, log_sigma=None, prior_family="primary"):
    """Prior density in recorded coordinates, including optional scale prior."""
    if revision == "working_domain":
        widths = config[prior_family+"_prior_sd"]
        size = len(coordinates)
        if size not in (5, 6):
            return Target(Status.INVALID, None, "Wrong working-domain coordinate count")

        triples = zip(config["working_domain"][:size], widths[:size], config["prior_mean"][:size], strict=True)
        likelihood = config["likelihood"]
        scale = (log(likelihood["log_sigma_prior_median"]), likelihood["log_sigma_prior_sd"])

    elif revision in ("shared_slope", "distinct_slopes"):
        widths = config["widths"] if revision == "shared_slope" else config["shared_widths"]
        if len(coordinates) != (5 if revision == "shared_slope" else 6):
            return Target(Status.INVALID, None, "Wrong archived coordinate count")

        triples = zip(config["bounds"], widths, (0.,)*5, strict=True)
        scale = (config["log_sigma_prior"] if revision == "shared_slope" else
                 (config["log_sigma_center"], config["log_sigma_width"]))

    else:
        return Target(Status.UNSUPPORTED, None, "Unknown prior revision")

    if not all(map(isfinite, coordinates)) or (log_sigma is not None and not isfinite(log_sigma)):
        return Target(Status.INVALID, None, "Nonfinite coordinate")

    terms = [truncated_normal(x, *bounds, width, center)
             for x, (bounds,width,center) in zip(coordinates, triples)]
    if revision == "distinct_slopes":
        if delta_width not in config["delta_widths"]:
            return Target(Status.UNSUPPORTED, None, "Unarchived delta width")

        beta_g, delta = coordinates[4:]
        terms.append(truncated_normal(delta, -beta_g, .75-beta_g, delta_width))

    for term in terms:
        if term.status != Status.OK:
            return term

    scale_density = 0. if log_sigma is None else normal(log_sigma, *scale)
    return Target(Status.OK, sum(term.value for term in terms) + scale_density)
