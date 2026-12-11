"""Linear Gaussian oracle with an exact log-gain/log-amplitude gauge."""
from dataclasses import replace
from math import inf
from time import perf_counter

import numpy as np
from scipy.stats import multivariate_normal, norm

from precipitation_toolkit.models.core import Audit, CallableModel, Capabilities, Channel, Event, Experiment, Forcing, Key, Mode, Reading
from .bayes import predictive, sample
from .inference import Coordinate, Problem, optimize, profile
from .measurement import Gaussian, Likelihood, Observation


def fixture():
    names = ("offset", "log_product", "log_ratio")
    model_channel = Channel("log_signal", "1", "log signal")
    experiment = Experiment("line", "linear", Forcing("none"), batch="independent-1")
    t = np.array([-1., -.2, .5, 1.4])
    design = np.column_stack((np.ones(len(t)), t, np.zeros(len(t))))
    y = np.array([-.65, .28, .52, 1.6])
    cov = .18**2 * (.75*np.eye(len(t)) + .25)
    capabilities = Capabilities({"log_signal": model_channel}, frozenset({"linear"}), frozenset({"none"}),
                               frozenset({"sample"}), True, False, True, False, False, False,
                               True, False, False, Mode.SIMULATION)

    def call(p, e, request, options):
        return [Reading(k, model_channel, p["offset"]+(k.event.time_s-2)*p["log_product"])
                for k in request.keys]

    model = CallableModel(capabilities, call, Audit("independent linear", "1", "", "", ""), lambda p: None)
    rows = [Observation(f"line-{i}", Key(Event(experiment.run_id, str(i), time+2, "sample"),
                                       model_channel.name), model_channel, value,
                        experiment.batch, f"sample-{i}", "fixed analytic fixture")
            for i, (time, value) in enumerate(zip(t, y, strict=True))]
    return names, model, experiment, rows, design, y, cov


def run(out, sampler, backend):
    t0 = perf_counter()
    names, model, experiment, rows, design, y, cov = fixture()
    likelihood = Likelihood(model, [experiment], [
        Gaussian(rows, cov, measure="physical", covariance_basis="log-signal units squared")],
        independence="One declared covariance block")
    posterior_cov = np.linalg.inv(np.eye(3) + design.T @ np.linalg.solve(cov, design))
    center = posterior_cov @ design.T @ np.linalg.solve(cov, y)
    prior = lambda p: float(norm.logpdf(list(p.values())).sum())
    problem = Problem([Coordinate(n, -inf, inf) for n in names], likelihood.evaluate, prior)
    starts = [[-1., 0., -2.], [1., 2., 2.], [0., -1., 1.], [2., .5, -1.]]
    maps = optimize(problem, starts, posterior=True, max_evaluations=500)
    ml = optimize(problem, starts, fixed={"log_ratio": 0.}, max_evaluations=500)
    ml_oracle = np.linalg.lstsq(np.linalg.solve(np.linalg.cholesky(cov), design[:, :2]),
                               np.linalg.solve(np.linalg.cholesky(cov), y), rcond=None)[0]
    for fit in maps:
        assert fit["success"]
        np.testing.assert_allclose(fit["x"], center, atol=1e-5)

    for fit in ml:
        assert fit["success"]
        np.testing.assert_allclose(fit["x"][:2], ml_oracle, atol=1e-5)

    np.testing.assert_allclose(likelihood.evaluate(problem.parameters(center)).value,
                               multivariate_normal.logpdf(y, mean=design@center, cov=cov), atol=1e-12)
    null_profile = profile(problem, "log_ratio", [-2., 0., 2.], [starts[0]], max_evaluations=500)
    assert np.ptp([row["starts"][0]["score"] for row in null_profile]) < 1e-10
    sample_starts = center + np.asarray(starts) @ np.linalg.cholesky(posterior_cov).T
    chains, diagnostic = sample(problem, sample_starts, 1.35*np.linalg.cholesky(posterior_cov),
                                seed=418121, warmup=750, draws=4300, sampler=sampler,
                                backend=backend, destination=out/"analytic_chains")
    result = dict(elapsed_s=perf_counter()-t0, map_runs=maps, ml_runs=ml, profile=null_profile,
                  ml_oracle=ml_oracle.tolist(), sampler=diagnostic, calls=problem.calls,
                  support_rejections=problem.outside, failures=problem.failures,
                  data=[dict(id=o.id, event=o.key.event.archived, value=o.value) for o in rows],
                  prior="independent standard normals in offset, log product, log ratio",
                  covariance=cov.tolist(), design=design.tolist())
    if chains is None:
        return result, None

    samples = chains.reshape(-1, 3)
    mcse = np.array([d["mcse_mean"] for d in diagnostic["diagnostics"].values()])
    np.testing.assert_array_less(abs(samples.mean(0)-center), 5*mcse)
    cov_estimate = np.cov(samples.T)
    cov_mcse = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            products = (chains[..., i]-center[i])*(chains[..., j]-center[j])
            cov_mcse[i, j] = diagnostics_mean_mcse(products, backend)

    np.testing.assert_array_less(abs(cov_estimate-posterior_cov), 5*cov_mcse)
    probs = [.05, .5, .95]
    endpoints = np.quantile(samples, probs, axis=0)
    oracle_q = center+norm.ppf(np.array(probs)[:, None])*np.sqrt(np.diag(posterior_cov))
    quantile_mcse = np.array([[np.sqrt(q*(1-q)/backend.ess(backend.split(
        chains[..., j] <= endpoints[i,j])))*np.sqrt(posterior_cov[j,j])/norm.pdf(norm.ppf(q))
        for j in range(3)] for i,q in enumerate(probs)])
    np.testing.assert_array_less(abs(endpoints-oracle_q), 5*quantile_mcse)
    holdout = replace(rows[0], id="new-point", key=Key(Event("line", "new", 4., "sample"),
                                                    rows[0].channel.name), value=2.1)
    target = Likelihood(model, [experiment], [Gaussian([holdout], [[.18**2]], measure="physical",
                                                       covariance_basis="log-signal units squared")],
                        independence="New independent observation")
    predictions = predictive(target, map(problem.parameters, samples), seed=18231)
    expected = np.array([1., 2., 0.])
    latent_oracle_var = expected@posterior_cov@expected
    for series, var in (("latent", latent_oracle_var), ("observed", latent_oracle_var+.18**2)):
        values = np.array([r["values"][0][series] for r in predictions["records"]]).reshape(chains.shape[:2])
        mean = float(expected@center)
        mean_mcse = diagnostics_mean_mcse(values, backend)
        var_mcse = diagnostics_mean_mcse((values-mean)**2, backend)
        assert abs(values.mean()-mean) < 5*mean_mcse
        assert abs(values.var()-var) < 5*var_mcse
        predictions[series] = dict(mean=float(values.mean()), variance=float(values.var()),
                                   mean_oracle=mean, variance_oracle=float(var), mean_mcse=mean_mcse,
                                   variance_mcse=var_mcse,
                                   quantiles=np.quantile(values, probs).tolist())

    result["posterior"] = dict(mean=samples.mean(0).tolist(), covariance=cov_estimate.tolist(),
                               correlations=np.corrcoef(samples.T).tolist(), quantiles=endpoints.tolist(),
                               oracle_mean=center.tolist(), oracle_covariance=posterior_cov.tolist(),
                               oracle_quantiles=oracle_q.tolist(), quantile_mcse=quantile_mcse.tolist(),
                               covariance_mcse=cov_mcse.tolist())
    result["elapsed_s"] = perf_counter()-t0
    return result, predictions


def diagnostics_mean_mcse(x, backend):
    return float(x.std(ddof=1)/np.sqrt(backend.ess(backend.split(x))))
