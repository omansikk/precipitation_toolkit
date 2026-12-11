"""Independent executable examples. No precipitation model is imported."""
from math import log, pi, sqrt
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve
from scipy.special import roots_hermitenorm
from scipy.stats import norm

from precipitation_toolkit.models.core import Channel, Event, Key, Status
from precipitation_toolkit.diagnostics.example import save
from precipitation_toolkit.diagnostics.sensitivity import Frame, Output, finite_difference
from precipitation_toolkit.inference.measurement import Gaussian, Observation, random_intercept_covariance
from .bayes import mixture_utility
from .design import conditional, feasible_sets, from_sensitivity, gaussian_eig, metrics, pareto

NAMES = ("offset","slope","unseen")


def external_model(p, outputs):
    """Opaque observable callable with only an exact-key request."""
    return Frame({o.key:("ok",p["offset"]+(float.fromhex(o.key[2])-1)*p["slope"]) for o in outputs})


def linear():
    first = ("charge-1","S1",(1.).hex(),"sample","signal","opaque","1")
    second = ("charge-1","S2",np.nextafter(1.,2.).hex(),"sample","signal","opaque","1")
    outputs = [Output(k,"1") for k in (first,second)]
    points = [0.2,.3,0.]
    record = finite_difference(lambda p:external_model(p,outputs),outputs,NAMES,points,[-2]*3,[2]*3,
                               [.02,.01,.005])
    original = np.array([[1.,0.,0.]])
    repeat = original.copy()
    alternate = np.array([[1.,2.,0.]])
    orthogonal = np.array([[0.,0.,1.]])
    joint = random_intercept_covariance(.5,sqrt(.75),["same","same"])
    spec = from_sensitivity(record,joint,np.ones(3))
    np.testing.assert_allclose(spec["matrix"].T@spec["matrix"],np.diag([8/7,0,0]),atol=1e-12)
    old, cond = conditional(original,repeat,joint)
    np.testing.assert_allclose(np.vstack((old,cond)).T@np.vstack((old,cond)),
                               np.vstack((original,repeat)).T@solve(joint,np.vstack((original,repeat)),assume_a="pos"))
    targets = {"offset":[1.,0,0],"slope":[0,1.,0],"unseen":[0,0,1.]}
    prediction = np.array([[1.,1.,0.]])
    prior = np.eye(3)
    current = solve(np.eye(3)+original.T@original,np.eye(3),assume_a="pos")
    np.testing.assert_allclose(current,np.diag([.5,1,1]))
    candidate = {"repeat":cond,"new_same":repeat,"new_shift":alternate,"independent_unseen":orthogonal}
    results = {}
    for key,j in candidate.items():
        total = np.vstack((old,j))
        local = metrics(total,targets=targets,prediction=prediction)
        regularized = metrics(total,targets=targets,prediction=prediction,prior_factor=prior)
        oracle_cov = solve(np.eye(3)+total.T@total,np.eye(3),assume_a="pos")
        np.testing.assert_allclose(regularized["prediction_covariance"],prediction@oracle_cov@prediction.T)
        np.testing.assert_allclose(list(regularized["c"].values()),np.diag(oracle_cov))
        results[key] = dict(likelihood=local,posterior=regularized,incremental_EIG=gaussian_eig(j,current))

    offers = [dict(id="repeat",batch="charge-1",cost=1,sample="S1",volume=1),
              dict(id="new_same",batch="charge-2",cost=1,exclusive="condition"),
              dict(id="new_shift",batch="charge-2",cost=1,exclusive="condition"),
              dict(id="independent_unseen",batch="charge-2",cost=1,requires=["new_shift"])]
    options = list(feasible_sets(offers,{"S1":1},4,existing=["charge-1"],overhead={"charge-2":2}))
    oracle = {():0,("repeat",):1,("new_same",):3,("new_shift",):3,("repeat","new_same"):4,
              ("repeat","new_shift"):4,("new_shift","independent_unseen"):4}
    assert dict(options) == oracle
    scored = [dict(offers=keys,cost=cost,gain=gaussian_eig(np.vstack([candidate[k] for k in keys]),current)
                   if keys else 0.) for keys,cost in options]
    return dict(candidate=results,current_covariance=current,exact_output_keys=[o.key for o in outputs],
                sensitivity=spec, conditional_repeat=cond, candidates=offers, feasible=scored, pareto=pareto(scored,"gain"),
                common_offset_subspace=metrics(old,subspace=np.eye(3)[:,:1],targets={"offset":[1.,0,0]}))


def density_f4(y, mu):
    channel = Channel("signal","1","linear")
    key = Key(Event("oracle","future",1.,"sample"),"signal")
    row = Observation("future",key,channel,float(y[0]),"next-charge","future","synthetic",
                      status=Status.ZERO if y[0]==0 else Status.OK)
    return Gaussian([row],[[1.]],measure="physical",covariance_basis="signal squared").density(mu,{})


def oracle_binary(weights, means, sd):
    def integrand(z,i):
        y = means[i]+sd*z
        logdens = norm.logpdf((y-np.asarray(means))/sd)-log(sd)
        return norm.pdf(z) * (logdens[i]-np.logaddexp(*(logdens+np.log(weights))))

    return sum(w*quad(integrand,-12,12,args=(i,),epsabs=2e-12)[0] for i,w in enumerate(weights))


def bayesian():
    start = perf_counter()
    # Oracle integrates the continuous conditional/marginal log-density entropy difference.
    output_sd = sqrt(3.)
    exact = gaussian_eig([[2.]],[[.5]])
    continuous = quad(lambda z:-norm.pdf(z)*norm.logpdf(output_sd*z,scale=output_sd),-12,12,
                      epsabs=1e-12)[0] - .5*log(2*pi*np.e)
    np.testing.assert_allclose(exact,continuous,atol=1e-11)
    estimates = {}
    for n in (9,17,25):
        nodes, weights = roots_hermitenorm(n)
        estimates[n] = mixture_utility(weights/sqrt(2*pi), (sqrt(2)*nodes)[:,None], [[1.]],
                                       order=48,density=density_f4 if n==9 else None)

    if abs(estimates[25]-exact)>2e-5:
        raise AssertionError(estimates)

    cases = {}
    for label, w, mu in (("identical",[.5,.5],[0.,0.]),("moderate",[.5,.5],[-1.,1.]),
                          ("separated",[.3,.7],[-12.,12.]),("asymmetric",[.25,.75],[-1.2,.65])):
        values = {n:mixture_utility(w,np.array(mu)[:,None],[[1.]],order=n,
                                    density=density_f4 if n==24 else None) for n in (24,48,96)}
        oracle = oracle_binary(w,mu,1.)
        reverse = mixture_utility(w[::-1],np.array(mu[::-1])[:,None],[[1.]],order=96)
        np.testing.assert_allclose([values[96],reverse],oracle,atol=1e-7)
        entropy = -np.dot(w,np.log(w))
        assert -1e-10 <= oracle <= entropy+1e-10
        cases[label] = dict(weights=w,means=mu,entropy=entropy,quadrature=values,oracle=oracle,reverse=reverse)

    # Integrate independent Gaussian random intercept analytically in each label.
    nuisance = oracle_binary([.5,.5],[-1.,1.],sqrt(2))
    nuisance_h = mixture_utility([.5,.5],np.array([[-1.],[1.]]),[[2.]],order=96)
    np.testing.assert_allclose(nuisance,nuisance_h,atol=1e-8)
    return dict(gaussian_EIG=exact,continuous_oracle=continuous,discrete_EIG=estimates,model_labels=cases,
                gaussian_nuisance_variance=1.,model_label_EIG_integrating_nuisance=nuisance,
                seconds=perf_counter()-start)


def main(out):
    save(out/"external_linear.json",linear())
    save(out/"external_bayes_and_model_labels.json",bayesian())
    assert not any(n in sys.modules for n in ("precipitation_toolkit.models.native","precipitation_toolkit.data.native","precipitation_toolkit.models.engine"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
