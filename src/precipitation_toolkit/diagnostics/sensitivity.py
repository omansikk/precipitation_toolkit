"""Finite local sensitivities for an exact, ordered observable request."""
from dataclasses import dataclass
from math import isfinite, log

import numpy as np


@dataclass(frozen=True)
class Output:
    key: tuple
    unit: str
    transform: str = "linear"
    minimum: float = 0.


@dataclass(frozen=True)
class Frame:
    readings: dict
    status: str = "ok"
    audit: dict | None = None


def finite_difference(model, outputs, names, point, lower, upper, steps, *, floor=1e-7):
    """Model returns Frame with exact keys and (status, value) readings."""
    x, lo, hi = (np.array(seq, dtype=float) for seq in (point, lower, upper))
    if (len(set(names)) != len(names) or not (len(names) == len(x) == len(lo) == len(hi))
            or not np.isfinite(x).all() or not (np.all(lo <= x) and np.all(x <= hi))
            or len(steps) < 3 or not all(isfinite(h) and h > 0 for h in steps)
            or not all(a > b for a, b in zip(steps, steps[1:]))
            or len({o.key for o in outputs}) != len(outputs)
            or any(o.transform not in {"linear", "log"} for o in outputs)):
        raise ValueError("Invalid coordinates, request or step ladder")

    records, cache = {}, {}

    def read(z):
        token = tuple(float(v).hex() for v in z)
        if token in cache:
            return cache[token]

        try:
            frame = model(dict(zip(names, map(float, z), strict=True)))

        except Exception as exc:
            frame = Frame({}, "exception", {"reason": str(exc)})

        if not isinstance(frame, Frame) or not isinstance(frame.readings, dict):
            frame = Frame({}, "malformed_frame")

        extra = set(frame.readings) - {o.key for o in outputs}
        values, statuses = [], []
        for o in outputs:
            item = frame.readings.get(o.key, ("missing", None))
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                item = ("malformed_reading", None)

            status, value = item
            if not isinstance(status, str) or not status:
                status = "malformed_status"

            if frame.status not in ("ok", "partial") or extra:
                status = "unexpected_key" if extra else frame.status

            if status == "ok":
                if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.number))
                        or np.iscomplexobj(value) or not isfinite(value)):
                    status = "malformed_value"

                elif o.transform == "log" and value <= o.minimum:
                    status = "nonpositive_or_near_zero"

            values.append((log(value) if o.transform == "log" else value) if status == "ok" else np.nan)
            statuses.append(status)

        records[token] = dict(point_hex=token, status=frame.status, row_status=statuses,
                              audit=frame.audit or {}, transformed_values=values)
        cache[token] = (np.array(values), statuses, token)
        return cache[token]

    read(x)
    columns = []
    for j, name in enumerate(names):
        direction = np.eye(len(x))[j]
        hmax = steps[0]
        if x[j] - hmax >= lo[j] and x[j] + hmax <= hi[j]:
            offsets, weights, stencil = (-1, 1), (-.5, .5), "central"

        elif x[j] + 2*hmax <= hi[j]:
            offsets, weights, stencil = (0, 1, 2), (-1.5, 2., -.5), "forward"

        elif x[j] - 2*hmax >= lo[j]:
            offsets, weights, stencil = (0, -1, -2), (1.5, -2., .5), "backward"

        else:
            offsets, weights, stencil = (), (), "outside_support"

        levels = []
        for h in steps:
            calls = [read(x + d*h*direction) for d in offsets]
            derivative = (sum(w*a for w, (a, _, _) in zip(weights, calls, strict=True)) / h
                          if calls and all(d == 0 or x[j]+d*h != x[j] for d in offsets)
                          else np.full(len(outputs), np.nan))
            levels.append(dict(h=h, values=derivative, calls=[t for _, _, t in calls]))

        matrix = np.stack([r["values"] for r in levels])
        error = np.max(np.abs(np.diff(matrix, axis=0)), axis=0)
        roundoff_scale = np.maximum(1., np.abs(read(x)[0]))
        error += 16*np.finfo(float).eps*roundoff_scale/steps[-1]
        values = matrix[-1]
        status = np.where(~np.isfinite(error), "incomplete",
                          np.where(error <= floor + .05*np.abs(values), "step_stable", "step_unstable"))
        columns.append(dict(parameter=name, stencil=stencil, levels=levels,
                            derivative=values, error=error, row_status=status))

    return dict(outputs=outputs, columns=columns, evaluations=list(records.values()))


def contrasts(n):
    """Orthonormal Helmert rows spanning the sum-zero subspace."""
    if n < 2:
        raise ValueError("At least two bins are required")

    matrix = np.zeros((n-1, n))
    for j in range(1, n):
        matrix[j-1, :j+1] = np.r_[np.ones(j), -j] / np.sqrt(j*(j+1))

    return matrix


def whiten(covariance, *, subspace=None):
    """Require a declared independent subspace for singular covariance."""
    cov = np.asarray(covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.allclose(
            cov, cov.T, atol=0., rtol=1e-12) or not np.isfinite(cov).all():
        raise ValueError("Require finite symmetric covariance")

    eigen = np.linalg.eigvalsh(cov)
    tol = max(cov.shape) * np.finfo(float).eps * max(abs(eigen))
    if eigen[0] < -tol:
        raise ValueError("Indefinite covariance")

    p = np.eye(len(cov)) if subspace is None else np.asarray(subspace)
    if p.ndim != 2 or p.shape[1] != len(cov) or not np.allclose(p @ p.T, np.eye(len(p))):
        raise ValueError("Require orthonormal support rows")

    projected = p @ cov @ p.T
    if np.linalg.eigvalsh(projected)[0] <= tol:
        raise ValueError("Singular covariance requires explicit independent contrasts")

    return np.linalg.solve(np.linalg.cholesky(projected), p)


def spectrum(jac, error, weights, scales, *, mesh_delta=None):
    j, e, w, s = map(np.asarray, (jac, error, weights, scales))
    active = np.any(w != 0, axis=0)
    if not np.isfinite(j[active]).all() or not np.isfinite(e[active]).all():
        return dict(status="incomplete_required_rows")

    scaled = (w[:, active] @ j[active]) * s
    error_bound = np.linalg.norm((np.abs(w[:, active]) @ e[active]) * s, ord=2)
    mesh_shift = None
    if mesh_delta is not None:
        delta = np.asarray(mesh_delta)[active]
        if not np.isfinite(delta).all():
            return dict(status="incomplete_refinement", matrix=scaled)

        mesh_shift = np.linalg.norm((w[:, active] @ delta) * s, ord=2)

    _, singular, vh = np.linalg.svd(scaled, full_matrices=True)
    threshold = max(error_bound, mesh_shift or 0., np.finfo(float).eps * max(scaled.shape) * singular[0])
    rank = int(sum(singular > threshold))
    return dict(status="conditional", matrix=scaled, weights=w, scales=s, singular_values=singular,
                right_vectors=vh, rank=rank, threshold=threshold, step_error_bound=error_bound,
                mesh_shift=mesh_shift, weak_vectors=vh[rank:])
