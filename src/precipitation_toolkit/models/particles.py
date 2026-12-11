"""Compact-particle geometry, kinetics and optical observation map."""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

def compact_diameter(volume):
    return np.cbrt(np.asarray(volume) * (6 / np.pi))

def material_volume(diameter):
    return np.asarray(diameter)**3 * (np.pi / 6)

@dataclass(frozen=True)
class Kinetics:
    # Illustrative common values, chosen independently of measured PSDs.
    kb: float = 6e11  # particles per m³ suspension per second
    kg: float = 1e-9  # m/s
    birth_diameter: float = 0.8e-6
    alpha: float = 0.4
    beta: float = 0.3
    c_ref: float = 1000 / 1.75  # 1 mol / corrected 1.75 L pre-withdrawal charge
    a_ref: float = 300.  # nominal anchor ammonia-N mol/m³
    ph_ref: float = 10.4

    def __post_init__(self):
        if not all(math.isfinite(x) and x >= 0 for x in
                   (self.kb, self.kg, self.alpha, self.beta)):
            raise ValueError("Invalid kinetic coefficients")

        if not all(math.isfinite(x) and x > 0 for x in
                   (self.birth_diameter, self.c_ref, self.a_ref)):
            raise ValueError("Invalid birth diameter or reference scales")



@dataclass(frozen=True)
class Grid:
    """Edges describe plotting/control intervals. State is point masses at pivots."""

    pivots: np.ndarray

    def __post_init__(self):
        v = np.asarray(self.pivots, dtype=float)
        if v.ndim != 1 or len(v) < 2:
            raise ValueError("at least two one-dimensional pivots are required")

        if not np.all(np.isfinite(v)) or v[0] <= 0 or np.any(np.diff(v) <= 0):
            raise ValueError("pivots must be positive, finite and strictly increasing")

        spacing = np.diff(v)
        with np.errstate(over="ignore"):
            upper = v[-1] + spacing[-1]

        lower = v[0] - min(v[0] / 2, spacing[0] / 2)
        edges = np.r_[lower, v[:-1] + spacing / 2, v[-1] + spacing[-1] / 2]
        if (lower <= 0 or not np.isfinite(upper) or np.any(edges[:-1] >= v)
                or np.any(edges[1:] <= v)):
            raise ValueError("grid has unrepresentable edges or upper ghost pivot")

        v = v.copy()
        v.flags.writeable = False
        object.__setattr__(self, "pivots", v)

    @property
    def growth_spacing(self):
        spacing = np.diff(self.pivots)
        return np.r_[spacing, spacing[-1]]

    @property
    def ghost(self):
        return self.pivots[-1] + self.growth_spacing[-1]



@lru_cache(maxsize=32)
def fixed_grid(dx, lower, upper):
    intervals = round((upper - lower) / dx)
    if not np.isclose(lower + intervals * dx, upper, rtol=0, atol=1e-12):
        raise ValueError("Domain must contain an integer number of intervals")

    # Use the same lattice origin for every resolution, including on shared domain pivots.
    offset = round((lower - 0.4) / dx)
    if not np.isclose(0.4 + offset * dx, lower, rtol=0, atol=1e-12):
        raise ValueError("Lower pivot must lie on the fixed lattice")

    pivots = material_volume((0.4 + dx * np.arange(offset, offset + intervals + 1)) * 1e-6)
    return Grid(pivots)

def observe(volume_m3, count, phi=0.0, edges_um=None):
    """Project extensive counts on material-volume pivots to envelope diameters.

    Optional bins are [left, right), with the final right edge included.
    Fractions are bin/point masses. No density per diameter is implied.
    """
    v, n = (np.asarray(x, dtype=float) for x in (volume_m3, count))
    if (v.ndim != 1 or n.shape != v.shape or not np.isfinite(v).all()
            or not np.isfinite(n).all() or (v <= 0).any() or (n < 0).any()
            or not 0 <= phi < 1):
        raise ValueError("Require finite positive volumes, nonnegative counts and 0 <= phi < 1")

    edges = None if edges_um is None else np.asarray(edges_um, dtype=float)
    if edges is not None and (edges.ndim != 1 or edges.size < 2
                              or not np.isfinite(edges).all() or (edges <= 0).any()
                              or (np.diff(edges) <= 0).any()):
        raise ValueError("Require positive strictly increasing diameter bin edges")

    order = np.argsort(v[n > 0])
    v, n = v[n > 0][order], n[n > 0][order]
    if not n.size:
        return dict(status="empty", d43_um=None, geometric_mean_um=None, gsd=None,
                    dv_um=None, diameter_um=None, number_fraction=None, volume_fraction=None,
                    number_bin_fraction=None, volume_bin_fraction=None)

    d = np.cbrt(v) * (6 / np.pi / (1 - phi)) ** (1 / 3) * 1e6
    nr = n / n.max()
    nr /= nr.sum()
    # Compute volume weights in log space to avoid overflow in n*v.
    log_weight = np.log(n) + np.log(v)
    w = np.exp(log_weight - log_weight.max())
    w /= w.sum()
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    logs = np.log(d)
    mean_log = w @ logs
    nb = vb = None
    if edges is not None:
        if d[0] < edges[0] or d[-1] > edges[-1]:
            raise ValueError("Projection edges must cover all populated pivots")

        nb = np.histogram(d, edges, weights=nr)[0]
        vb = np.histogram(d, edges, weights=w)[0]

    return dict(status="ok", d43_um=float(w @ d), geometric_mean_um=float(np.exp(mean_log)),
                gsd=float(np.exp(np.sqrt(w @ (logs - mean_log) ** 2))),
                dv_um=d[np.searchsorted(cdf, [0.1, 0.5, 0.9])], diameter_um=d,
                number_fraction=nr, volume_fraction=w, number_bin_fraction=nb,
                volume_bin_fraction=vb)
