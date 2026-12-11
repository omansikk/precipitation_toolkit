"""Small deterministic Gaussian-mixture utilities in nats."""
from math import pi, sqrt

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp, roots_hermitenorm


def mixture_utility(weights, means, covariance, *, order=48, labels=None, density=None):
    """Apply one-dimensional Hermite integration to a common-covariance mean span.

    The normalized density callback can bind the Gaussian measurement operator.
    Inputs are in one coherent measurement scale and all nodes share the same covariance.
    """
    w, means = np.asarray(weights,dtype=float), np.asarray(means,dtype=float)
    if (w.ndim != 1 or means.ndim != 2 or len(w) != len(means) or
            not np.isfinite(means).all() or np.any(w <= 0) or not np.isclose(w.sum(),1.,rtol=0.,atol=1e-14)):
        raise ValueError("Require normalized positive masses and finite conditional means")

    labels = np.arange(len(w)) if labels is None else np.asarray(labels)
    if labels.shape != w.shape:
        raise ValueError("One label per latent node")

    factor = cholesky(covariance,lower=True)
    centers = solve_triangular(factor,(means-means[0]).T,lower=True).T
    _, s, vh = np.linalg.svd(centers,full_matrices=False)
    if len(s)>1 and s[1] > 1e-12*s[0]:
        raise ValueError("Only one varying whitened observation direction is supported")

    if s[0] == 0:
        return 0.

    axis = vh[0]
    knots, mass = roots_hermitenorm(order)
    logw = np.log(w)
    result = 0.
    for i, wi in enumerate(w):
        group = labels == labels[i]
        for k, wk in zip(knots,mass,strict=True):
            z = centers[i] + k*axis
            if density is None:
                ll = -.5*np.sum((centers-z)**2,axis=1)

            else:
                y = means[0] + factor @ z
                ll = np.array([density(y,m) for m in means])

            if not np.isfinite(ll).all():
                raise ValueError("Nonfinite normalized generative density")

            weighted = ll+logw
            result += wi*wk/sqrt(2*pi)*(logsumexp(weighted[group])-np.log(w[group].sum())-logsumexp(weighted))

    return float(result)
