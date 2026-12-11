import json
from pathlib import Path
import os
import unittest

import numpy as np
from scipy.linalg import solve
from precipitation_toolkit.diagnostics.sensitivity import Frame, Output, contrasts, finite_difference

from precipitation_toolkit.design.bayes import mixture_utility
from precipitation_toolkit.design.design import (DesignError, conditional, feasible_sets, from_sensitivity, gaussian_eig, metrics,
                       pareto, validate_measurements)
from precipitation_toolkit.design.example import linear, oracle_binary


class Designs(unittest.TestCase):
    def test_external_oracle(self):
        d = linear()
        self.assertAlmostEqual(d["candidate"]["repeat"]["likelihood"]["c"]["offset"],7/8)
        self.assertEqual(d["candidate"]["new_shift"]["likelihood"]["rank"],2)
        self.assertIsNone(d["candidate"]["new_shift"]["likelihood"]["c"]["unseen"])
        self.assertEqual(d["candidate"]["new_shift"]["likelihood"]["E"],0.)
        best = max(d["feasible"],key=lambda r:r["gain"])
        self.assertEqual(best["offers"],("new_shift","independent_unseen"))

    def test_conditioning_and_scale(self):
        a,b = np.array([[2.,1.],[1.,0.]]),np.array([[1.,-2.]])
        s = np.array([[1.,.2,.3],[.2,2.,-.4],[.3,-.4,1.]])
        aa,bb = conditional(a,b,s)
        j = np.vstack((a,b))
        np.testing.assert_allclose(aa.T@aa+bb.T@bb,j.T@solve(s,j))
        self.assertGreater(np.linalg.norm(bb.T@bb-b.T@b),.1)
        scales = np.array([4.,.25])
        v = np.array([.9,.31])
        self.assertAlmostEqual(np.linalg.norm((j*scales)@v)**2,np.linalg.norm(j@(scales*v))**2)

    def test_singular_and_numerical_resolution(self):
        a = np.diag([3.,1e-5])
        m = metrics(a,error=2e-5,targets={"x":[1,0],"null":[0,1]},prediction=[[0,1]])
        self.assertEqual(m["rank"],1)
        self.assertIsNone(m["D"])
        self.assertIsNone(m["A"])
        self.assertIsNone(m["prediction"])
        self.assertIsNone(m["c"]["null"])
        self.assertAlmostEqual(m["c"]["x"],1/9)
        self.assertEqual(metrics(a,error=1e-6)["rank"],2)
        regularized = metrics(a,error=2e-5,prior_factor=np.eye(2),targets={"null":[0,1]})
        self.assertEqual(regularized["rank"],1)
        self.assertAlmostEqual(regularized["c"]["null"],1)
        self.assertEqual(metrics(a,subspace=np.array([[1.],[0.]]))["E"],9)

    def test_gaussian_and_model_oracles(self):
        self.assertAlmostEqual(gaussian_eig([[2.]],[[.5]]),.5*np.log(3))
        m = np.array([[-1.],[1.]])
        self.assertAlmostEqual(mixture_utility([.5,.5],m,[[1.]],order=96),
                               oracle_binary([.5,.5],[-1.,1.],1.),places=10)
        self.assertEqual(mixture_utility([.5,.5],m*0,[[1.]]),0.)
        self.assertAlmostEqual(mixture_utility([.5,.5],m*20,[[1.]]),np.log(2))
        self.assertEqual(mixture_utility([.5,.5],m,[[1.]],labels=[0,0]),0.)
        with self.assertRaises(ValueError):
            mixture_utility([.3,.3,.4],[[0,0],[1,0],[0,1]],np.eye(2))

    def test_helmert_and_ties(self):
        p = contrasts(8)
        np.testing.assert_allclose(p@p.T,np.eye(7),atol=1e-14)
        np.testing.assert_allclose(p@np.ones(8),0.,atol=1e-14)
        rows = [dict(cost=1,g=2,id="a"),dict(cost=1,g=2,id="b"),dict(cost=2,g=2,id="c")]
        self.assertEqual([x["id"] for x in pareto(rows,"g")],["a","b"])

    def test_partial_required_key_rejection(self):
        a = ("a","s",(1.).hex(),"sample","x")
        b = ("a","s",np.nextafter(1.,2.).hex(),"sample","x")
        for model in (lambda p: Frame({b:("ok",p["x"])}),
                      lambda p: Frame({a:("ok",p["x"])},status="partial"),
                      lambda p: Frame({a:("ok",p["x"])},status="unsupported")):
            r = finite_difference(model,[Output(a,"1")],["x"],[0],[-1],[1],[.02,.01,.005])
            with self.assertRaisesRegex(DesignError,"Inspect exact-key prediction"):
                from_sensitivity(r,[[1]],[1])

        valid = finite_difference(lambda p:Frame({a:("ok",p["x"])}),[Output(a,"1")],
                                  ["x"],[0],[-1],[1],[.02,.01,.005])
        with self.assertRaises(DesignError):
            from_sensitivity(valid,[[1]],[1],parameter_dependent_covariance=True)

    def test_feasibility_and_lineage(self):
        k = ("a","s",(1.).hex(),"pre_sample","PSD","i","1")
        psd = dict(key=k,mode="existing_aliquot",kind="PSD",lineage="curve",batch="charge")
        other = psd | dict(key=(*k[:4],"D43","i","1"),kind="derived")
        repeat = psd | dict(key=(*k[:6],"2"),mode="technical_repeat")
        for invalid in ([psd,other],[psd,repeat],[psd,psd],[psd|dict(draw_changes=True)]):
            with self.assertRaises(DesignError):
                validate_measurements(invalid)

        validate_measurements([psd,other],joint_lineages=["curve"])
        validate_measurements([psd|dict(draw_changes=True,forcing_reprojected=True)])
        x = dict(id="x",batch="a",sample="s",volume=1.,cost=1.,destructive=True)
        y = x | dict(id="y",requires=["x"])
        failed = x | dict(id="failed",status="failure")
        self.assertEqual(dict(feasible_sets([x,y,failed],{"s":1.},10,overhead={"a":3})),
                         {():0,("x",):4})
        self.assertEqual(dict(feasible_sets([x,y],{"s":2.},10,overhead={"a":3}))[("x","y")],5.)


