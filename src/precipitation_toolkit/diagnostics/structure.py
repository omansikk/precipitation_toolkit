"""Necessary compact-population conditions and continuum gauge maps."""
from math import exp, inf, isfinite, log, log10

from scipy.optimize import brentq

TANGENT = brentq(lambda x: 2 * (1 - 1 / x) - log(x), 2, 10)
C = log(TANGENT)**2 / (TANGENT - 1)


def bound(d, gsd, birth, tolerance=0., upper=inf):
    if (not all(isfinite(x) for x in (d, gsd, birth, tolerance))
            or min(d, birth) <= 0 or gsd < 1 or tolerance < 0 or not upper >= birth):
        raise ValueError("Invalid diameter, support, width or tolerance")

    lo = max(birth, d * exp(-tolerance))
    hi = min(upper, d * exp(tolerance))
    width = max(0., log(gsd) - tolerance)
    ceiling = d * exp(tolerance) / (1 + width**2 / C)
    if lo > hi:
        return ceiling, "mean_outside"

    if hi == birth or lo == upper:
        variance = 0.

    else:
        m, u = hi / birth, upper / birth
        k = min(TANGENT, u)
        variance = C * (m - 1) if tolerance else (
            (m - 1) * log(k)**2 / (k - 1) if m <= k else log(m)**2)
        if upper < inf:
            raw = (m - 1) * log(k)**2 / (k - 1) if m <= k else log(m)**2
            chord = (lo / birth - 1) * log(u) / (u - 1)
            variance = min(variance, log(u)**2 / 4, raw - chord**2)

    return ceiling, "joint_width" if width**2 > variance + 2e-15 else "not_excluded"


def ph_shift(kb, kg, alpha, shift, power=1.):
    return kb * 10**(-power * alpha * shift), kg * 10**(-alpha * shift)


def ammonia_affine(rate, beta, scale, offset, reference):
    """Compensate A'=scale*A+offset with unchanged positive reference."""
    if scale <= 0 or reference <= 0:
        raise ValueError("Positive affine scale and reference required")

    slope = beta / scale
    return rate * exp(slope * (scale - 1 + offset / reference)), slope


def compact_scale(kb, kg, birth, scale):
    if scale <= 0:
        raise ValueError("Positive diameter scale required")

    return kb / scale**3, kg * scale, birth * scale


def constant_ph_direction(ph, reference=10.4):
    coefficient = (ph - reference) * log(10.)
    return (-coefficient, 0., 0., 1., 0., 0.)


def extensive_scale(initial, rates, draws, scale):
    """Scale all extensive terms with unchanged clocks, temperatures and pH."""
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Positive finite batch scale required")

    return (tuple(scale*x for x in initial),
            tuple(tuple(scale*x for x in r) for r in rates),
            tuple(scale*x for x in draws))
