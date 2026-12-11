"""Rank-normalized split diagnostics with positive monotone paired autocorrelation."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def split(x):
    half = x.shape[1]//2
    return np.concatenate([x[:, :half], x[:, -half:]])


def ranks(x):
    return ndtri((rankdata(x).reshape(x.shape)-.375)/(x.size+.25))


def variance(x):
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean()
    return within, (n-1)/n*within+x.mean(axis=1).var(ddof=1)


def autocov(x):
    n = x.shape[1]
    f = np.fft.rfft(x-x.mean(axis=1, keepdims=True), n=2*n, axis=1)
    return np.fft.irfft(f*f.conj(), axis=1)[:, :n]/n


def ess(x):
    w, var = variance(x)
    if var == 0:
        return float(x.size)

    rho = 1-(w-autocov(x).mean(axis=0))/var
    rho[0] = 1.
    n = rho.size//2*2
    pairs = rho[:n].reshape(-1, 2).sum(axis=1)
    bad = np.flatnonzero(pairs <= 0)
    pairs = pairs[:bad[0]] if bad.size else pairs
    tau = max(-1+2*np.minimum.accumulate(pairs).sum(), 1/np.log10(x.size))
    return float(x.size/tau)


def diagnose(x):
    rank = ranks(split(x))
    folded = ranks(split(np.abs(x-np.median(x))))
    ratios = [v/w if w > 0 else np.inf for w,v in [variance(z) for z in (rank,folded)]]
    q05, q95 = np.quantile(x,[.05,.95])
    return dict(rhat=float(np.sqrt(max(ratios))), bulk=ess(rank),
                tail=min(ess(split(x <= q05)), ess(split(x >= q95))),
                mcse_mean=float(x.std(ddof=1)/np.sqrt(ess(split(x)))))


def self_test():
    from scipy.signal import lfilter
    rng = np.random.default_rng(7748)
    x = rng.normal(size=(4, 6000))
    direct = x[:, :20]-x[:, :20].mean(axis=1, keepdims=True)
    desired = np.array([np.correlate(row,row,"full")[19:]/20 for row in direct])
    np.testing.assert_allclose(autocov(x[:, :20]), desired, atol=1e-14)
    iid = diagnose(x)
    correlated = diagnose(lfilter([1], [1,-.8], x, axis=1)[:, 100:])
    x[0] += 2
    assert iid["rhat"] < 1.01 and iid["bulk"] > 18000
    assert 1800 < correlated["bulk"] < 3500 and diagnose(x)["rhat"] > 1.1
    print("Diagnostic fixture checks passed", iid, correlated)


if __name__ == "__main__":
    self_test()
