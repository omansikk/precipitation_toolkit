import math
from dataclasses import replace
import sys
import unittest

from precipitation_toolkit.models.core import CallableModel, DiagnosticStatus, Key, Mode, Options, Series, Status
from precipitation_toolkit.models.observation import compact_atoms
from precipitation_toolkit.models.parameters import validate
from precipitation_toolkit.models.targets import Observation, gaussian, residuals
from precipitation_toolkit.models.toy import CAP, SIGNAL, SPECS, FedDecay, audit, fixture, opaque, oracle


class Toy(unittest.TestCase):
    def setUp(self):
        self.p, self.ex, self.req = fixture()
        self.rich = FedDecay().evaluate(self.p, self.ex, self.req)
        self.obs = [Observation(k, SIGNAL, 1.01*oracle(k.event.time_s)) for k in self.req.keys]

    def model(self, callable_):
        return CallableModel(replace(CAP, internal_state=False), callable_, audit("test"),
                             lambda p: validate(SPECS, p))

    def test_external_and_state_against_oracle(self):
        blackbox = opaque().evaluate(self.p, self.ex, self.req)
        self.assertEqual(self.rich.status, Status.OK)
        self.assertEqual(self.rich.readings, blackbox.readings)
        self.assertTrue(self.rich.states)
        self.assertFalse(blackbox.states)
        self.assertEqual(blackbox.audit.diagnostics, DiagnosticStatus.UNAVAILABLE)
        self.assertEqual(blackbox.audit, opaque().evaluate(self.p, self.ex, self.req).audit)
        self.assertEqual(blackbox.readings[1].value, blackbox.readings[2].value)
        self.assertNotEqual(blackbox.readings[1].key, blackbox.readings[2].key)
        for row in blackbox.readings:
            self.assertTrue(math.isclose(row.value, oracle(row.key.event.time_s), rel_tol=2e-14))

        expected = 4*(-.5*(math.log(1.01)/.1)**2-math.log(.1*math.sqrt(2*math.pi)))
        for result in (self.rich, blackbox):
            target = gaussian(residuals(self.req.keys, [result], self.obs), .1)
            self.assertEqual(target.status, Status.OK)
            self.assertAlmostEqual(target.value, expected, places=13)

        self.assertNotIn("precipitation_toolkit.models.native", sys.modules)
        self.assertNotIn("precipitation_toolkit.models.engine", sys.modules)
        self.assertNotIn("precipitation_toolkit.models.history", sys.modules)

    def test_failures_preserve_partial_history(self):
        for error, status in [(ArithmeticError("deliberate"), Status.NUMERICAL),
                              (TimeoutError("deliberate"), Status.TIMEOUT)]:
            def failed(*args):
                yield self.rich.readings[0]
                raise error

            result = self.model(failed).evaluate(self.p, self.ex, self.req)
            self.assertEqual(result.status, status)
            self.assertEqual(result.readings[0], self.rich.readings[0])
            self.assertEqual(result.readings[1].status, status)
            self.assertIsNone(gaussian(residuals(self.req.keys, [result], self.obs), .1).value)

    def test_key_and_units(self):
        rows = self.rich.readings
        shifted = replace(rows[0].key.event, time_s=math.nextafter(rows[0].key.event.time_s, math.inf))
        for output, status in [
            (rows[:-1], Status.INCOMPLETE), (rows+rows[:1], Status.DUPLICATE),
            ((replace(rows[0], key=Key(shifted, "signal")),)+rows[1:], Status.INCOMPLETE),
            ((replace(rows[0], channel=replace(SIGNAL, unit="mmol")),)+rows[1:], Status.UNIT),
            ((replace(rows[0], value=float("nan")),)+rows[1:], Status.NUMERICAL),
        ]:
            with self.subTest(status=status):
                result = self.model(lambda *args: output).evaluate(self.p, self.ex, self.req)
                self.assertEqual(result.status, status)
                self.assertEqual(gaussian(residuals(self.req.keys, [result], self.obs), .1).status, status)

        self.assertEqual(residuals(self.req.keys, [self.rich], self.obs[:-1]).status, Status.MISSING)
        self.assertEqual(residuals(self.req.keys, [self.rich], self.obs+self.obs[:1]).status, Status.DUPLICATE)
        for modified in (replace(self.obs[0], status=Status.CENSORED, loq=.1),
                         replace(self.obs[0], time_uncertainty_s=.05)):
            self.assertEqual(residuals(self.req.keys, [self.rich], [modified]+self.obs[1:]).status,
                             Status.UNSUPPORTED)

        repkey = replace(self.obs[0].key, replicate="2")
        self.assertEqual(residuals(self.req.keys+(repkey,),
            [replace(self.rich, readings=rows+(replace(rows[0], key=repkey),))],
            self.obs+[replace(self.obs[0], key=repkey)]).status, Status.UNSUPPORTED)

    def test_preflight_and_zero(self):
        def unused(*args):
            self.fail("Unsupported request reached model")

        model = self.model(unused)
        request = replace(self.req, keys=(replace(self.req.keys[0], channel="BET"),))
        self.assertEqual(model.evaluate(self.p, self.ex, request).status, Status.UNSUPPORTED)
        self.assertEqual(model.evaluate(self.p, self.ex, self.req, Options(seed=1)).status, Status.UNSUPPORTED)
        self.assertEqual(model.evaluate(self.p, self.ex, replace(
            self.req, series=(Series(0.,2.,"signal"),))).status, Status.UNSUPPORTED)
        self.assertEqual(model.evaluate(self.p | {"k":-1.}, self.ex, self.req).status, Status.INVALID)
        self.assertEqual(model.evaluate(self.p, self.ex, replace(self.req, keys=self.req.keys*2)).status,
                         Status.DUPLICATE)
        result = FedDecay().evaluate(self.p | {"gain":0.}, self.ex, self.req)
        self.assertTrue(all(r.value == 0. and r.status == Status.ZERO for r in result.readings))
        self.assertEqual(gaussian(residuals(self.req.keys, [result], self.obs), .1).status, Status.ZERO)
        lookup = CallableModel(replace(model.capabilities, mode=Mode.LOOKUP, arbitrary_times=False),
                               lambda *args: self.rich.readings, audit("lookup"), lambda p: None,
                               fixed_events=frozenset(k.event for k in self.req.keys))
        self.assertEqual(lookup.capabilities.mode, Mode.LOOKUP)
        self.assertEqual(lookup.evaluate(self.p, self.ex, self.req).status, Status.OK)
        shifted = replace(self.req.keys[0].event, time_s=.4)
        self.assertEqual(lookup.evaluate(self.p,self.ex,replace(self.req,
                         keys=(Key(shifted,"signal"),))).status, Status.UNSUPPORTED)

    def test_atoms_and_thinning(self):
        status, one = compact_atoms([2e-6], [3.])
        self.assertEqual(status, Status.OK)
        self.assertAlmostEqual(one["d43"]/2e-6, 1., places=14)
        self.assertEqual(one["gsd"], 1.)
        _, left = compact_atoms([1e-6, 2e-6], [8., 1.])
        _, right = compact_atoms([1e-6, 2e-6], [4., .5])
        self.assertAlmostEqual(left["d43"]/1e-6, 1.5, places=14)
        self.assertAlmostEqual(left["d32"]/1e-6, 4/3, places=14)
        self.assertAlmostEqual(left["gsd"], math.sqrt(2), places=14)
        self.assertEqual(left["m0"], 2*right["m0"])
        for metric in ("d43","d32","gsd"):
            self.assertEqual(left[metric], right[metric])

        status, empty = compact_atoms([1e-6], [0.])
        self.assertEqual((status, empty["m0"], empty["gsd"]), (Status.EMPTY, 0., None))


if __name__ == "__main__":
    unittest.main()
