"""Exact-key local design in a fixed scaled coordinate basis."""
from itertools import combinations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from precipitation_toolkit.diagnostics.sensitivity import spectrum, whiten


class DesignError(ValueError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(detail)


def from_sensitivity(record, covariance, scales, *, projection=None, refined=None,
                     parameter_dependent_covariance=False):
    """Use all declared rows of a complete sensitivity request."""
    if parameter_dependent_covariance:
        raise DesignError("unsupported_covariance", "Covariance must be parameter independent")

    j, error = (np.column_stack([c[k] for c in record["columns"]])
                for k in ("derivative", "error"))
    if refined is not None and (record["outputs"] != refined["outputs"] or
                               [c["parameter"] for c in record["columns"]] !=
                               [c["parameter"] for c in refined["columns"]]):
        raise DesignError("key_mismatch", "Refinement must use the same request and coordinates")

    rj = None if refined is None else np.column_stack([c["derivative"] for c in refined["columns"]])
    for result in (record, refined):
        if result is not None and any(r["status"] != "ok" or any(s != "ok" for s in r["row_status"])
                                      for r in result["evaluations"]):
            raise DesignError("incomplete_required_rows", "Inspect exact-key prediction records")

    answer = spectrum(j,error,whiten(covariance,subspace=projection),scales,
                      mesh_delta=None if rj is None else rj-j)
    if answer["status"] != "conditional":
        raise DesignError(answer["status"], "Inspect sensitivity records")

    return answer


def conditional(old, new, covariance):
    """Joint covariance in [old,new] row order. Both Jacobians already scaled."""
    covariance, old, new = map(np.asarray,(covariance,old,new))
    if covariance.shape != (len(old)+len(new),)*2:
        raise DesignError("invalid_covariance", "Joint covariance must cover all rows")

    # Block Cholesky is the Schur-complement factorization without subtraction.
    w = whiten(covariance)
    stack = w @ np.vstack((old,new))
    return stack[:len(old)], stack[len(old):]


def metrics(matrix, *, error=0., prior_factor=None, targets=None,
            prediction=None, prediction_weights=None, subspace=None):
    """The input matrix is already whitened and scaled. Prior factor rows are separate."""
    matrix = np.asarray(matrix,dtype=float)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all() or not np.isfinite(error) or error < 0:
        raise DesignError("invalid_information", "Require finite Jacobian and nonnegative resolution")

    n = matrix.shape[1]
    basis = np.eye(n) if subspace is None else np.asarray(subspace)
    if (basis.ndim != 2 or basis.shape[0] != n or basis.shape[1] == 0
            or not np.allclose(basis.T@basis,np.eye(basis.shape[1]))):
        raise DesignError("invalid_basis", "Require fixed orthonormal basis columns")

    matrix_used = matrix @ basis
    _, singular, vh = np.linalg.svd(matrix_used,full_matrices=True)
    threshold = max(error,np.finfo(float).eps*max(matrix_used.shape)*singular[0])
    rank = int(sum(singular>threshold))
    active, vectors = singular[:rank], vh[:rank]
    if prior_factor is not None:
        p = np.asarray(prior_factor,dtype=float) @ basis
        if not np.isfinite(p).all() or np.linalg.matrix_rank(p) != basis.shape[1]:
            raise DesignError("invalid_prior", "Require proper prior precision on scoring basis")

        augmented = np.vstack((matrix_used,p))
        _, active, vectors = np.linalg.svd(augmented,full_matrices=False)

    full = len(active) == basis.shape[1]
    answers = dict(information=matrix.T@matrix, rank=rank, threshold=threshold,
                   singular_values=singular, null_basis=basis@vh[rank:].T,
                   D=None, A=None, E=0., c={}, prediction=None,
                   regularized=prior_factor is not None)
    if full:
        answers.update(D=float(2*np.log(active).sum()),A=float(np.sum(active**-2)),E=float(active[-1]**2))

    for label, direction in (targets or {}).items():
        target = np.asarray(direction) @ basis
        coefficients = vectors @ target
        residual = target - vectors.T @ coefficients
        estimable = np.linalg.norm(residual) <= 1e-10*np.linalg.norm(target)
        answers["c"][label] = float(np.sum((coefficients/active)**2)) if estimable else None

    if prediction is not None:
        prediction = np.atleast_2d(prediction) @ basis
        coeff = prediction @ vectors.T
        residual = prediction - coeff @ vectors
        estimable = np.linalg.norm(residual,axis=1) <= 1e-10*np.linalg.norm(prediction,axis=1)
        if estimable.all():
            z = coeff/active
            cov = z @ z.T
            w = np.ones(len(cov)) if prediction_weights is None else np.asarray(prediction_weights)
            if w.shape != (len(cov),) or not np.isfinite(w).all() or np.any(w < 0):
                raise DesignError("invalid_weights", "Prediction trace weights must be finite and nonnegative")

            answers.update(prediction_covariance=cov,prediction=float(w@np.diag(cov)))

    return answers


def gaussian_eig(matrix, current_covariance):
    root = cholesky(current_covariance,lower=True)
    singular = np.linalg.svd(np.asarray(matrix)@root,compute_uv=False)
    return float(.5*np.log1p(singular**2).sum())


def feasible_sets(specs, capacities, budget, *, existing=(), overhead=None):
    """Enumerate feasible portfolios and charge each selected batch overhead once."""
    ids_declared = {x["id"] for x in specs}
    if (len(ids_declared) != len(specs) or not np.isfinite(budget) or budget < 0 or any(
            x["cost"] < 0 or not np.isfinite(x["cost"]) or x.get("volume",0) < 0
            or not np.isfinite(x.get("volume",0)) or not set(x.get("requires",())) <= ids_declared
            for x in specs)):
        raise DesignError("invalid_cost_specification", "Check cost, volume, identity and dependency declarations")

    fixed = overhead or {}
    if any(b not in fixed or not np.isfinite(fixed[b]) or fixed[b]<0
           for b in {x["batch"] for x in specs} - set(existing)):
        raise DesignError("invalid_cost_specification", "Every independent charge requires a fixed cost")

    if any(not np.isfinite(v) or v<0 for v in capacities.values()):
        raise DesignError("invalid_sample", "Capacities must be finite and nonnegative")

    for size in range(len(specs)+1):
        for chosen in combinations(specs,size):
            ids = {x["id"] for x in chosen}
            groups = [x["exclusive"] for x in chosen if x.get("exclusive")]
            if len(groups) != len(set(groups)):
                continue

            if any(not set(x.get("requires",())) <= ids or x.get("status","ok") != "ok" for x in chosen):
                continue

            usage = {}
            for x in chosen:
                if x.get("destructive") and not x.get("sample"):
                    raise DesignError("invalid_sample", "Destructive assay requires sample capacity")

                if x.get("sample") and x.get("volume",0):
                    sample = x["sample"]
                    usage[sample] = usage.get(sample,0.) + x["volume"]

            if any(value > capacities.get(key,0.) for key,value in usage.items()):
                continue

            batches = {x["batch"] for x in chosen} - set(existing)
            cost = sum(x["cost"] for x in chosen) + sum(fixed[b] for b in batches)
            if cost <= budget:
                yield tuple(x["id"] for x in chosen), cost


def pareto(rows, value, *, tolerance=1e-10):
    eligible = sorted((r for r in rows if r[value] is not None),key=lambda r:(r["cost"],-r[value]))
    front, best = [], -np.inf
    for r in eligible:
        if r[value] > best+tolerance:
            best = r[value]
            front.append(r)

        elif front and r["cost"] == front[-1]["cost"] and abs(r[value]-best) <= tolerance:
            front.append(r)

    return front


def validate_measurements(rows, *, joint_lineages=(), independent_groups=False):
    """Reject unmodeled dependence or absent acquisition capability before scoring."""
    seen, groups = set(), {}
    for row in rows:
        key = tuple(row["key"])
        try:
            t = float.fromhex(key[2])

        except (IndexError, ValueError, TypeError, OverflowError) as exc:
            raise DesignError("invalid_key", "Invalid binary64 timestamp") from exc

        if (len(key) != 7 or not all(isinstance(k,str) for k in key) or not np.isfinite(t)
                or t < 0 or t.hex() != key[2] or key[2].startswith("-") or key in seen):
            raise DesignError("invalid_key", "Require unique, canonical measurement keys")

        seen.add(key)
        if row.get("draw_changes") and not row.get("forcing_reprojected"):
            raise DesignError("unsupported_schedule", "Reproject any changed withdrawal forcing")

        if row["mode"] not in {"new_charge","existing_aliquot","idealized_noninvasive","technical_repeat"}:
            raise DesignError("unsupported_capability", "Unknown acquisition mode")

        groups.setdefault(row["lineage"],[]).append(row)

    if len(groups)>1 and not independent_groups:
        raise DesignError("unknown_dependence", "Declare conditional cross-group independence or supply joint lineage")

    for group, items in groups.items():
        if len({r.get("batch") for r in items}) != 1:
            raise DesignError("invalid_lineage", "One sample lineage cannot span multiple physical charges")

        kinds = {r["kind"] for r in items}
        repeat = any(r["mode"] == "technical_repeat" for r in items)
        if (repeat or {"PSD","derived"} <= kinds) and group not in joint_lineages:
            raise DesignError("unknown_dependence", "Joint covariance required for technical repeats or same-curve outputs")
