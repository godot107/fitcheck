"""Profile-likelihood interval for the mean of a fitted family.

Each family is rewritten in terms of (mean, nuisance parameters). For a candidate mean m, the nuisance
parameters are re-maximized; the interval is every m whose best log-likelihood is within
chi2_1(level) / 2 of the overall peak. Unlike Wald or a percentile bootstrap, it follows the real
(often lopsided) shape of the likelihood; stats-lab lesson 5 measures the difference.
"""
import numpy as np
from scipy import optimize, special, stats  # noqa: F401

LOG2PI = np.log(2 * np.pi)


# Each family, written as (mean m, nuisance nu), as a factory: data -> loglik(m, nu). Where a family has
# sufficient statistics, the data are reduced to a few sums once, so each evaluation is O(1).
# tests/test_core.py checks every one against scipy.stats.
def _exponential(x):
    n, s = len(x), x.sum()
    return lambda m, nu: -n * np.log(m) - s / m


def _gamma(x):
    n, s, sl = len(x), x.sum(), np.log(x).sum()
    def ll(m, nu):
        a = np.exp(nu[0])
        sc = m / a
        return (a - 1) * sl - s / sc - n * (special.gammaln(a) + a * np.log(sc))
    return ll


def _weibull(x):
    n, lx = len(x), np.log(x)
    slx = lx.sum()
    def ll(m, nu):
        c = np.exp(nu[0])
        lsc = np.log(m) - special.gammaln(1 + 1 / c)
        return n * (np.log(c) - c * lsc) + (c - 1) * slx - np.exp(c * (lx - lsc)).sum()
    return ll


def _lognormal(x):
    n, lx = len(x), np.log(x)
    slx, sl2 = lx.sum(), (lx**2).sum()
    def ll(m, nu):
        sig = np.exp(nu[0])
        mu = np.log(m) - sig**2 / 2
        return -slx - n * (np.log(sig) + LOG2PI / 2) - (sl2 - 2 * mu * slx + n * mu**2) / (2 * sig**2)
    return ll


def _normal(x):
    n, s, s2 = len(x), x.sum(), (x**2).sum()
    def ll(m, nu):
        sd = np.exp(nu[0])
        return -n * (np.log(sd) + LOG2PI / 2) - (s2 - 2 * m * s + n * m**2) / (2 * sd**2)
    return ll


def _student_t(x):
    n = len(x)
    def ll(m, nu):
        df, sc = 1 + np.exp(nu[0]), np.exp(nu[1])
        z2 = ((x - m) / sc) ** 2
        return n * (special.gammaln((df + 1) / 2) - special.gammaln(df / 2) - 0.5 * np.log(df * np.pi) - np.log(sc)) \
            - (df + 1) / 2 * np.log1p(z2 / df).sum()
    return ll


def _poisson(k):
    n, s, c = len(k), k.sum(), special.gammaln(k + 1).sum()
    return lambda m, nu: special.xlogy(s, m) - n * m - c


def _negative_binomial(k):
    n, s, c = len(k), k.sum(), special.gammaln(k + 1).sum()
    def ll(m, nu):
        r = np.exp(nu[0])
        return special.gammaln(k + r).sum() - n * special.gammaln(r) - c + n * r * np.log(r / (r + m)) \
            + s * np.log(m / (r + m))
    return ll


def _bernoulli(y):
    n, s = len(y), y.sum()
    return lambda m, nu: special.xlogy(s, m) + special.xlog1py(n - s, -m)


# family -> (loglik factory, starting nuisance from the MLE fit's params)
MEAN_PARAMETERIZED = {
    "exponential": (_exponential, lambda p: []),
    "gamma": (_gamma, lambda p: [np.log(p["shape"])]),
    "weibull": (_weibull, lambda p: [np.log(p["shape"])]),
    "lognormal": (_lognormal, lambda p: [np.log(p["shape"])]),
    "normal": (_normal, lambda p: [np.log(p["sigma"])]),
    # Student t: the mean is the location (defined only when degrees of freedom > 1)
    "student_t": (_student_t, lambda p: [np.log(max(p["shape"] - 1, 1e-3)), np.log(p["scale"])]),
    "poisson": (_poisson, lambda p: []),
    "negative_binomial": (_negative_binomial, lambda p: [np.log(p["size"])]),
    "bernoulli": (_bernoulli, lambda p: []),
}
BOUNDED_ABOVE_BY_ONE = {"bernoulli"}
REAL_LINE = {"normal", "student_t"}


def supports(family):
    return family in MEAN_PARAMETERIZED


def profile_mean_interval(x, fit, level=0.95):
    """`fit` is a families.Fit. By invariance, the MLE of the mean is the fitted distribution's mean."""
    family = fit.family
    factory, nuis0 = MEAN_PARAMETERIZED[family]
    raw = factory(np.asarray(x, float))
    start = np.asarray(nuis0(fit.params), float)

    def loglik(m, nu):
        if m < 0 and family not in REAL_LINE:
            return -np.inf
        with np.errstate(all="ignore"):
            v = raw(m, nu)
        return v if np.isfinite(v) else -np.inf

    def best_loglik(m):
        if start.size == 0:
            return loglik(m, start)
        if start.size == 1:  # one nuisance parameter: bracketed 1-D search around the MLE value
            res = optimize.minimize_scalar(lambda v: -loglik(m, [v]), bracket=(start[0] - 1, start[0] + 1))
            return -res.fun
        res = optimize.minimize(lambda nu: -loglik(m, nu), start, method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-8})
        return -res.fun

    m_hat = fit.mean
    if not np.isfinite(m_hat):
        raise ValueError(f"{family} fit has no finite mean (e.g. Student t with df <= 1)")
    peak = max(fit.loglik, best_loglik(m_hat))
    cut = stats.chi2.ppf(level, 1) / 2
    drop = lambda m: peak - best_loglik(m) - cut

    if family in BOUNDED_ABOVE_BY_ONE:  # a probability: search inside (0, 1), boundary MLEs are one-sided
        eps = 1e-12
        lo = optimize.brentq(drop, eps, m_hat) if m_hat > eps and drop(eps) > 0 else 0.0
        hi = optimize.brentq(drop, m_hat, 1 - eps) if m_hat < 1 - eps and drop(1 - eps) > 0 else 1.0
        return (lo, hi)

    def edge(direction):
        if family in REAL_LINE:
            step = max(abs(m_hat), 1.0) * 0.1
            far = m_hat + direction * step
            while drop(far) < 0:
                step *= 2
                far = m_hat + direction * step
            return optimize.brentq(drop, *sorted((m_hat, far)))
        if direction < 0:  # positive parameters: walk down geometrically toward 0
            if m_hat <= 0:
                return 0.0
            far = m_hat / 2
            while drop(far) < 0:
                far /= 2
                if far < 1e-12:
                    return 0.0
            return optimize.brentq(drop, far, m_hat)
        far = m_hat * 1.5 if m_hat > 0 else 1e-3
        while drop(far) < 0:
            far *= 2
        return optimize.brentq(drop, m_hat, far)

    return (edge(-1), edge(+1))
