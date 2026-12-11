from dataclasses import replace
from math import inf
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import lognorm, multivariate_normal, norm

from precipitation_toolkit.models.core import Event, Experiment, Forcing, Key, Quantity, Reading, Status
from precipitation_toolkit.models.targets import Target
from precipitation_toolkit.inference.analytic import fixture
from precipitation_toolkit.inference.bayes import diagnostics, predictive, sample
from precipitation_toolkit.inference.inference import Coordinate, Problem, delta_prior, optimize
from precipitation_toolkit.inference.measurement import Gaussian, Likelihood, Observation, random_intercept_covariance


class Inference(unittest.TestCase):
    def setUp(self):
        _, self.model, self.exp, self.rows, _, _, _ = fixture()

    def block(self, rows, covariance, measure="physical", **kwargs):
        return Gaussian(rows, covariance, measure=measure, covariance_basis="fixture coordinate", **kwargs)

    def test_gaussian_and_censor_densities(self):
        probe = replace(self.rows[0], value=2.)
        for measure, oracle in (("physical", norm.logpdf(2., 1., .3)),
                                ("log", norm.logpdf(np.log(2.), 0., .3)),
                                ("lognormal", lognorm.logpdf(2., .3))):
            b = self.block([probe], [[.09]], measure)
            self.assertAlmostEqual(b.density([1.], {}), oracle, places=12)

        for side in ("upper", "lower"):
            row = replace(probe, value=None, status=Status.CENSORED, limit=1., censor=side)
            for family in ("physical", "lognormal"):
                mu = (100. if side == "lower" else -100.) if family == "physical" else np.exp(
                    100. if side == "lower" else -100.)
                z = (1-mu)/.3 if family == "physical" else -np.log(mu)/.3
                self.assertAlmostEqual(self.block([row], [[.09]], family).density([mu], {}),
                                       norm.logcdf(z) if side == "lower" else norm.logsf(z), places=8)

        row = replace(probe, value=0., status=Status.ZERO)
        self.assertAlmostEqual(self.block([row], [[1.]]).density([0.], {}), norm.logpdf(0.))
        with self.assertRaises(ValueError):
            self.block([row], [[1.]], "lognormal")

        with self.assertRaises(ValueError):
            self.block([row, self.rows[1]], [[1., .2], [.2, 1.]], "log")

        cens = replace(probe, value=None, status=Status.CENSORED, censor="lower", limit=1.)
        with self.assertRaises(ValueError):
            self.block([cens, self.rows[1]], [[1., .2], [.2, 1.]])

    def test_normalization_and_prior_measure(self):
        def density(y, measure):
            return np.exp(self.block([replace(self.rows[0], value=y)], [[.5]], measure).density([1.4], {}))

        self.assertAlmostEqual(quad(lambda y: density(y, "physical"), -inf, inf)[0], 1.)
        self.assertAlmostEqual(quad(lambda y: density(y, "lognormal"), 0., inf)[0], 1.)
        self.assertAlmostEqual(quad(lambda z: density(np.exp(z), "log"), -20, 20)[0], 1.)
        target = lambda p: Target(Status.OK, 0.)
        x = Coordinate("sigma", -inf, inf, transform="exp", prior_measure="physical")
        p = Problem([x], target, lambda p: lognorm.logpdf(p["sigma"], .6))
        self.assertAlmostEqual(p.evaluate([.3], posterior=True).value, norm.logpdf(.3, scale=.6))
        scale = self.block([self.rows[0]], [[.16]], log_scale="log_noise")
        self.assertAlmostEqual(scale.density([0.], {"log_noise": np.log(2.)}),
                               norm.logpdf(self.rows[0].value, scale=.8))
        for width in (.1, .2, .4):
            for g in (0., .3, .75):
                self.assertAlmostEqual(quad(lambda b: np.exp(delta_prior(g, b, width)), 0, .75)[0], 1.)

    def test_replicates_and_dependence(self):
        first = self.rows[0]
        second = replace(first, id="tech1", key=replace(first.key, replicate="tech1"), value=-.55)
        cov = random_intercept_covariance(.1, .2, ("sample", "sample"))
        np.testing.assert_allclose(cov, [[.05, .04], [.04, .05]])
        block = self.block([first, second], cov)
        weights = {"offset": 0., "log_product": .5}
        lik = Likelihood(self.model, [self.exp], [block], independence="Known marginal sample intercept")
        self.assertAlmostEqual(lik.evaluate(weights).value,
                               multivariate_normal.logpdf([first.value, second.value],
                                                          mean=[-.5, -.5], cov=cov))
        for rows, C in (([first, second], np.eye(2)), ([first, first], cov)):
            with self.assertRaises(ValueError):
                Likelihood(self.model, [self.exp], [self.block(rows, C)], independence="Declared")

        with self.assertRaises(ValueError):
            Likelihood(self.model, [self.exp], [self.block([first], [[1.]])], independence="")

        np.testing.assert_allclose(random_intercept_covariance(.1, .2, ("a", "b")), .05*np.eye(2))

    def test_psd_support_and_derived_summary(self):
        first = self.rows[0]
        rows = [replace(first, id=f"bin-{i}", key=replace(first.key, channel=f"bin_{i}"),
                        channel=replace(first.channel, name=f"bin_{i}", basis="volume bin fraction"),
                        value=v, status=status) for i, (v, status) in enumerate(
                            [(0., Status.ZERO), (.4, Status.OK), (.6, Status.OK)])]
        b = self.block(rows, .01*np.eye(2), "contrast", edges=[1., 2., 3., 4.], weighting="volume")
        self.assertAlmostEqual(b.density([0., .4, .6], {}), -np.log(.01*2*np.pi))
        np.testing.assert_allclose(b.contrast @ np.ones(3), 0., atol=1e-14)
        self.assertAlmostEqual(b.simulate([0., .4, .6], {}, np.random.default_rng(42)).sum(), 1.)
        with self.assertRaises(ValueError):
            b.density([.2, .4, .6], {})

        with self.assertRaises(ValueError):
            self.block(rows, np.ones((2,2)), "contrast", edges=[1., 2., 3., 4.], weighting="volume")

        with self.assertRaises(ValueError):
            Likelihood(self.model, [self.exp], [b, self.block([first], [[1.]])], independence="Declared")

    def test_exact_key_failure_and_exclusions(self):
        row = self.rows[0]
        p = {"offset": 0., "log_product": .5}
        wrong_basis = replace(row, channel=replace(row.channel, basis="other"))
        wrong_unit = replace(row, channel=replace(row.channel, unit="m"))
        for wrong in (wrong_unit, wrong_basis):
            L = Likelihood(self.model, [self.exp], [self.block([wrong], [[1.]])], independence="One")
            self.assertEqual(L.evaluate(p).status, Status.UNIT)

        missing = replace(self.rows[1], value=None, status=Status.MISSING)
        L = Likelihood(self.model, [self.exp], [self.block([row], [[1.]])],
                       excluded=[missing], independence="One")
        self.assertTrue(L.evaluate(p).status == Status.OK and L.requests[0][1].keys == (row.key,))
        original_call = self.model.call
        self.model.call = lambda *args: []
        self.assertEqual(L.evaluate(p).status, Status.INCOMPLETE)
        self.assertEqual(predictive(L, [p], seed=2)["status"], "incomplete_aggregate_withheld")
        self.model.call = lambda *args: [Reading(row.key, row.channel, None, Status.UNDEFINED)]
        self.assertEqual(L.evaluate(p).status, Status.UNDEFINED)
        self.model.call = lambda *args: [Reading(replace(row.key, event=replace(
            row.key.event, phase="end")), row.channel, 1.)]
        self.assertEqual(L.evaluate(p).status, Status.INCOMPLETE)
        self.model.call = lambda *args: original_call(*args)*2
        self.assertEqual(L.evaluate(p).status, Status.DUPLICATE)

    def test_optimizer_failure_and_support_are_distinct(self):
        prob = Problem([Coordinate("x", 0., 1.)],
                       lambda p: Target(Status.NUMERICAL, None, "forward failed"),
                       lambda p: 0.)
        self.assertEqual(prob.evaluate([-1.], posterior=True).status, Status.SUPPORT)
        fit = optimize(prob, [[.5]])[0]
        self.assertFalse(fit["success"])
        self.assertIsNone(fit["score"])
        self.assertEqual(len(prob.failures), 1)
        prob = Problem([Coordinate("x", 0., 1.)],
                       lambda p: Target(Status.OK, -(p["x"]-.4)**2), lambda p: 0.)
        self.assertFalse(optimize(prob, [[.1]], max_evaluations=3)[0]["success"])

    def test_state_rich_boundary(self):
        from precipitation_toolkit.models.toy import FedDecay, SIGNAL
        experiment = Experiment("decay", "fed_decay", Forcing("piecewise_constant", (
            (0., Quantity(0., "mol/s", "model input")),)),
            initial=(("amount", Quantity(2., "mol", "model amount")),), batch="decay-1")
        key = Key(Event("decay", "one", 1., "sample"), "signal")
        expected = 6*np.exp(-.4)
        row = Observation("one", key, SIGNAL, expected, experiment.batch, "one", "analytic")
        block = self.block([row], [[.04]])
        L = Likelihood(FedDecay(), [experiment], [block], independence="Known synthetic noise")
        self.assertAlmostEqual(L.evaluate(dict(k=.4, gain=3.)).value, norm.logpdf(0., scale=.2))

    def test_sampler_failure_withholds_and_reproducibility(self):
        import tempfile
        from precipitation_toolkit.inference import chain_diagnostics as d
        from precipitation_toolkit.inference.sampler import metropolis as sampler
        coordinates = [Coordinate("x", -inf, inf)]
        starts = [[-.6], [-.3], [.2], [.4]]
        def execute(problem, output):
            return sample(problem, starts, [[1.]], seed=108, warmup=5, draws=25,
                          sampler=sampler, backend=d, destination=output)

        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            invalid = Problem(coordinates, lambda p: Target(Status.NUMERICAL, None, "test failure"),
                              lambda p: norm.logpdf(p["x"]))
            samples, result = execute(invalid, root/"failed")
            self.assertIsNone(samples)
            self.assertEqual(len(invalid.failures), 4)
            self.assertEqual(result["status"], "withheld")
            good = Problem(coordinates, lambda p: Target(Status.OK, 0.), lambda p: norm.logpdf(p["x"]))
            execute(good, root/"a")
            execute(good, root/"b")
            for i in range(4):
                name = f"chain_{i}.npz"
                np.testing.assert_array_equal(np.load(root/"a"/name)["chain"],
                                              np.load(root/"b"/name)["chain"])

    def test_diagnostics_and_independent_oracle(self):
        from precipitation_toolkit.inference import chain_diagnostics as d
        x = np.random.default_rng(8192).normal(size=(4, 2000))
        result = diagnostics(x, d)
        self.assertEqual(result["status"], "ok")
        # Independent direct autocovariance and paired ESS oracle on a short fixed panel.
        y = x[:, :128]
        n = y.shape[1]
        z = y-y.mean(1, keepdims=True)
        ac = np.stack([np.sum(z[:, :n-k]*z[:, k:], axis=1)/n for k in range(n)], axis=1)
        np.testing.assert_allclose(d.autocov(y), ac, atol=1e-14)
        w = y.var(axis=1, ddof=1).mean()
        v = (n-1)*w/n + np.var(y.mean(1), ddof=1)
        rho = np.r_[1., 1-(w-ac.mean(0)[1:])/v]
        collected = []
        for a,b in zip(rho[::2], rho[1::2], strict=True):
            if a+b <= 0:
                break

            collected.append(min(a+b, collected[-1]) if collected else a+b)

        self.assertAlmostEqual(d.ess(y), y.size/max(2*sum(collected)-1, 1/np.log10(y.size)))
        self.assertEqual(diagnostics(x[:, :5], d)["status"], "insufficient_or_stuck")
        stuck = x.copy()
        stuck[0] = 3.
        self.assertEqual(diagnostics(stuck, d)["status"], "insufficient_or_stuck")
        x[0] += 5.
        self.assertEqual(diagnostics(x, d)["status"], "failed_gate")


if __name__ == "__main__":
    unittest.main()
