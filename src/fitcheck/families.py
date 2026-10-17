"""Candidate distribution families, grouped by the kind of data they describe.

Every fit is maximum likelihood (scipy's `fit`, or a closed form). Positive families fix the location
at 0 so they have the usual 1-2 parameters.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class Fit:
    family: str
    params: dict
    loglik: float
    k: int
    dist: object = field(repr=False)  # frozen scipy distribution

    @property
    def aic(self):
        return 2 * self.k - 2 * self.loglik

    @property
    def mean(self):
        return float(self.dist.mean())


def _continuous(name, scipy_dist, fixed_loc=True):
    def fit(x):
        if fixed_loc:
            *shape, loc, scale = scipy_dist.fit(x, floc=0)
        else:
            *shape, loc, scale = scipy_dist.fit(x)
        frozen = scipy_dist(*shape, loc=loc, scale=scale)
        params = {**{f"shape{i or ''}": s for i, s in enumerate(shape)}, "scale": scale}
        if not fixed_loc:
            params["loc"] = loc
        return Fit(name, params, float(frozen.logpdf(x).sum()), len(shape) + 1 + (not fixed_loc), frozen)
    return fit


def _normal(x):
    mu, sd = x.mean(), x.std(ddof=0)  # MLE divides by n
    d = stats.norm(mu, sd)
    return Fit("normal", {"mu": mu, "sigma": sd}, float(d.logpdf(x).sum()), 2, d)


def _exponential(x):
    d = stats.expon(scale=x.mean())
    return Fit("exponential", {"rate": 1 / x.mean()}, float(d.logpdf(x).sum()), 1, d)


def _poisson(k):
    d = stats.poisson(k.mean())
    return Fit("poisson", {"lambda": k.mean()}, float(d.logpmf(k).sum()), 1, d)


def _negbinom(k):
    from scipy import optimize

    def nll(t):
        mu, r = np.exp(t)
        return -stats.nbinom.logpmf(k, r, r / (r + mu)).sum()

    res = optimize.minimize(nll, [np.log(max(k.mean(), 1e-3)), 0.0], method="Nelder-Mead")
    mu, r = np.exp(res.x)
    d = stats.nbinom(r, r / (r + mu))
    return Fit("negative_binomial", {"mu": mu, "size": r}, -res.fun, 2, d)


def _bernoulli(y):
    p = y.mean()
    d = stats.bernoulli(p)
    return Fit("bernoulli", {"p": p}, float(d.logpmf(y).sum()), 1, d)


FAMILIES = {
    "positive": {"exponential": _exponential, "gamma": _continuous("gamma", stats.gamma),
                 "weibull": _continuous("weibull", stats.weibull_min), "lognormal": _continuous("lognormal", stats.lognorm)},
    "real": {"normal": _normal, "student_t": _continuous("student_t", stats.t, fixed_loc=False)},
    "count": {"poisson": _poisson, "negative_binomial": _negbinom},
    "binary": {"bernoulli": _bernoulli},
}


def infer_kind(x):
    x = np.asarray(x, float)
    if set(np.unique(x)) <= {0.0, 1.0}:
        return "binary"
    if np.all(x >= 0) and np.allclose(x, np.round(x)):
        return "count"
    return "positive" if np.all(x > 0) else "real"


def fit_all(x, kind):
    """Fit every family for this kind of data; sorted best (lowest AIC) first."""
    x = np.asarray(x, float if kind in ("positive", "real") else int)
    fits = []
    for name, f in FAMILIES[kind].items():
        try:
            fits.append(f(x))
        except Exception as e:  # a family that fails to fit is reported, not fatal
            print(f"warning: {name} failed to fit: {e}")
    return sorted(fits, key=lambda f: f.aic)
