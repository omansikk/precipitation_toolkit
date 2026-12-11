import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from precipitation_toolkit.diagnostics.example import analytic
from precipitation_toolkit.diagnostics.sensitivity import Frame, Output, contrasts, finite_difference, spectrum, whiten
from precipitation_toolkit.diagnostics.structure import C, TANGENT, ammonia_affine, bound, compact_scale, extensive_scale, ph_shift


class Mathematics(unittest.TestCase):
    def test_compact_bounds(self):
        self.assertAlmostEqual(C,.6476102378919,places=10)
        self.assertAlmostEqual(TANGENT,4.9215536345675,places=10)
        self.assertAlmostEqual(2*(TANGENT-1)/TANGENT,math.log(TANGENT),places=13)
        for positions, w in [([1.,TANGENT],[.99,.01]),([1.,2.,9.],[.2,.6,.2]),([2.],[1.])]:
            logs = np.log(positions)
            s2 = w @ logs**2-(w @ logs)**2
            d = w @ np.array(positions)
            self.assertLessEqual(s2,C*(d-1)-(w@logs)**2+1e-14)
            self.assertEqual(bound(d,math.exp(math.sqrt(s2)),1.,upper=max(positions))[1],"not_excluded")

        self.assertEqual(bound(.8,1.,1.)[1],"mean_outside")
        self.assertEqual(bound(1.,1.1,1.)[1],"joint_width")
        self.assertEqual(bound(2.,2.,1.,upper=2.1)[1],"joint_width")
        for args in [(1.,.99,1.),(1.,1.,0.),(1.,1.,1.,0.,.9)]:
            with self.assertRaises(ValueError):
                bound(*args)

    def test_gauge_rates_and_moments(self):
        kb,kg = ph_shift(5.,2.,.7,.3,1.5)
        self.assertAlmostEqual(kb*10**(.7*.3*1.5),5.)
        self.assertAlmostEqual(kg*10**(.7*.3),2.)
        for beta in (.25,.60):
            rate,slope=ammonia_affine(2.,beta,1.4,-20.,300.)
            for a in (100.,300.,450.):
                self.assertAlmostEqual(rate*math.exp(-slope*(1.4*a-20.-300.)/300.),
                                       2.*math.exp(-beta*(a-300.)/300.))

        kb,kg,b = compact_scale(5.,2.,1.5,3.)
        sizes = np.array([1.5,1.5+2.,1.5+2.*3])
        scaled = b+kg*np.array([0.,1.,3.])
        n = 5.*np.array([.5,1.,1.5])
        ns = kb*np.array([.5,1.,1.5])
        np.testing.assert_allclose(scaled,3*sizes)
        np.testing.assert_allclose(n*sizes**3,ns*scaled**3)
        w=n*sizes**3 / (n@sizes**3)
        self.assertAlmostEqual(w @ np.log(sizes)**2-(w @ np.log(sizes))**2,
                               w @ np.log(scaled)**2-(w @ np.log(scaled))**2)
        initial,feed,draw=extensive_scale([1.,4.],[[2.,.5]],[.3],4.)
        total=np.array(initial)+2*np.array(feed[0])
        base=np.array([5.,5.])
        np.testing.assert_allclose(total*(1-draw[0]/total[1]),4*base*(1-.3/base[1]))

    def test_covariance_subspace(self):
        h=contrasts(4)
        np.testing.assert_allclose(h@np.ones(4),0.,atol=1e-15)
        np.testing.assert_allclose(h@h.T,np.eye(3),atol=1e-15)
        cov=.01*(np.eye(4)-np.ones((4,4))/4)
        with self.assertRaises(ValueError):
            whiten(cov)

        w=whiten(cov,subspace=h)
        np.testing.assert_allclose(w@cov@w.T,np.eye(3),atol=1e-14)
        with self.assertRaises(ValueError):
            whiten(np.diag([1.,-1.]))

    def test_resolution_threshold(self):
        j=np.diag([1.,.005,.00001])
        w=np.eye(3)
        error=np.full((3,3),1e-5)
        self.assertEqual(spectrum(j,error,w,np.ones(3))["rank"],2)
        self.assertEqual(spectrum(j,error,w,np.ones(3),mesh_delta=np.diag([.01]*3))["rank"],1)

    def test_analytic_oracle(self):
        with TemporaryDirectory() as path:
            analytic(Path(path))


class Protocol(unittest.TestCase):
    def test_zero_missing_malformed_exact_keys(self):
        k=("test","first",(1.).hex(),"pre_sample")
        next_key=("test","first",math.nextafter(1.,2.).hex(),"pre_sample")
        outputs=[Output((*k,c),"1",t,1e-12) for c,t in
                 (("linear","linear"),("log","log"),("bad","linear"),("missing","linear"))]
        def call(_):
            return Frame({outputs[0].key:("ok",0.),outputs[1].key:("ok",1e-15),
                          outputs[2].key:("ok","2")}, "partial")

        args=(outputs,("x",),(0.,),(-1.,),(1.,),(.02,.01,.005))
        result=finite_difference(call,*args)
        self.assertEqual(result["evaluations"][0]["row_status"],
                         ["ok","nonpositive_or_near_zero","malformed_value","missing"])
        self.assertEqual(list(result["columns"][0]["row_status"]),["step_stable","incomplete","incomplete","incomplete"])
        self.assertEqual(result["columns"][0]["derivative"][0],0.)
        extra=finite_difference(lambda p:Frame({(*next_key,"linear"):("ok",0.)}),*args)
        self.assertEqual(extra["evaluations"][0]["row_status"],["unexpected_key"]*4)
        malformed=finite_difference(lambda p:None,*args)
        self.assertEqual(malformed["evaluations"][0]["row_status"],["malformed_frame"]*4)

    def test_stencil_support(self):
        visited=[]
        def call(p):
            x=p["x"]
            self.assertGreaterEqual(x,0.)
            self.assertLessEqual(x,1.)
            visited.append(x)
            return Frame({("y",):("ok",x*x)})

        ret=finite_difference(call,[Output(("y",),"1")],("x",),(.0001,),(0.,),(1.,),(.02,.01,.005))
        self.assertEqual(ret["columns"][0]["stencil"],"forward")
        self.assertAlmostEqual(ret["columns"][0]["derivative"][0],.0002,places=13)
        self.assertTrue(all(x >= .0001 for x in visited))


if __name__ == "__main__":
    unittest.main()
