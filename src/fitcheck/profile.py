"""Profile-likelihood interval for the mean of a fitted family.

Each family is rewritten in terms of (mean, nuisance parameters). For a candidate mean m, the nuisance
parameters are re-maximized; the interval is every m whose best log-likelihood is within
chi2_1(level) / 2 of the overall peak. Unlike Wald or a percentile bootstrap, it follows the real
(often lopsided) shape of the likelihood; stats-lab lesson 5 measures the difference.
"""
import numpy as np
from scipy import optimize, special, stats

# family -> (log-likelihood(x, mean, nuisance), starting nuisance from the MLE fit's params)
MEAN_PARAMETERIZED = {
    "exponential": (lambda x, m, nu: stats.expon.logpdf(x, scale=m).sum(), lambda p: []),
    "gamma": (lambda x, m, nu: stats.gamma.logpdf(x, np.exp(nu[0]), scale=m / np.exp(nu[0])).sum(),
              lambda p: [np.log(p["shape"])]),
    "weibull": (lambda x, m, nu: stats.weibull_min.logpdf(
                    x, np.exp(nu[0]), scale=m / special.gamma(1 + 1 / np.exp(nu[0]))).sum(),
                lambda p: [np.log(p["shape"])]),
    "lognormal": (lambda x, m, nu: stats.lognorm.logpdf(
                      x, np.exp(nu[0]), scale=np.exp(np.log(m) - np.exp(nu[0]) ** 2 / 2)).sum(),
                  lambda p: [np.log(p["shape"])]),
    "normal": (lambda x, m, nu: stats.norm.logpdf(x, m, np.exp(nu[0])).sum(), lambda p: [np.log(p["sigma"])]),
    # Student t: the mean is the location (defined only when degrees of freedom > 1)
    "student_t": (lambda x, m, nu: stats.t.logpdf(x, 1 + np.exp(nu[0]), loc=m, scale=np.exp(nu[1])).sum(),
                  lambda p: [np.log(max(p["shape"] - 1, 1e-3)), np.log(p["scale"])]),
    "poisson": (lambda k, m, nu: stats.poisson.logpmf(k, m).sum(), lambda p: []),
    "negative_binomial": (lambda k, m, nu: stats.nbinom.logpmf(k, np.exp(nu[0]), np.exp(nu[0]) / (np.exp(nu[0]) + m)).sum(),
                          lambda p: [np.log(p["size"])]),
    "bernoulli": (lambda y, m, nu: stats.bernoulli.logpmf(y, m).sum(), lambda p: []),
}
BOUNDED_ABOVE_BY_ONE = {"bernoulli"}
REAL_LINE = {"normal", "student_t"}


def supports(family):
    return family in MEAN_PARAMETERIZED


def profile_mean_interval(x, fit, level=0.95):
    """`fit` is a families.Fit. By invariance, the MLE of the mean is the fitted distribution's mean."""
    family = fit.family
    raw, nuis0 = MEAN_PARAMETERIZED[family]
    x = np.asarray(x)
    start = np.asarray(nuis0(fit.params), float)

    def loglik(m, nu):
        with np.errstate(all="ignore"):
            v = raw(x, m, nu)
        return v if np.isfinite(v) else -np.inf

    def best_loglik(m):
        if start.size == 0:
            return loglik(m, start)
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
