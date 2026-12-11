"""Observation operators for stated representations."""
from math import exp, isfinite, log, sqrt

from .core import Status


def compact_atoms(diameters_m, counts):
    """Number-weighted atoms with compact spherical volume weights."""
    pairs = tuple(zip(diameters_m, counts, strict=True))
    if any(not isfinite(d) or d <= 0 or not isfinite(n) or n < 0 for d,n in pairs):
        raise ValueError("Invalid compact atom")

    count = sum(n for _,n in pairs)
    if count == 0:
        return Status.EMPTY, dict(m0=0., d43=None, d32=None, gsd=None)

    l2, l3, l4 = (sum(n*d**j for d,n in pairs) for j in (2, 3, 4))
    weights = [(n*d**3/l3, log(d)) for d,n in pairs]
    center = sum(w*x for w,x in weights)
    return Status.OK, dict(m0=count, d43=l4/l3, d32=l3/l2,
                           gsd=exp(sqrt(sum(w*(x-center)**2 for w,x in weights))))
