"""Candidate 95% intervals for the quantity people usually report: the mean (or rate, or proportion).

Which ones are offered depends on the kind of data; `selfcheck` decides which to trust.
"""
import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)


def t_interval(x, level=0.95):
    n = len(x)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (x.mean() - h, x.mean() + h)


def bootstrap_bca(x, level=0.95, rng=None):
    r = stats.bootstrap((x,), np.mean, n_resamples=999, method="BCa", confidence_level=level,
                        random_state=rng).confidence_interval
    return (r.low, r.high)


def profile_likelihood(fit_fn):
    """Model-based: refit the chosen family to the data, then profile the likelihood of its mean."""
    from .profile import profile_mean_interval

    def interval(x, level=0.95, rng=None):
        return profile_mean_interval(x, fit_fn(x), level)
    return interval


def wilson(y, level=0.95):
    n, p = len(y), y.mean()
    z = stats.norm.ppf(0.5 + level / 2)
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (c - h, c + h)


def wald_proportion(y, level=0.95):
    n, p = len(y), y.mean()
    h = stats.norm.ppf(0.5 + level / 2) * np.sqrt(p * (1 - p) / n)
    return (max(0.0, p - h), min(1.0, p + h))


def clopper_pearson(y, level=0.95):
    """'Exact' interval from beta quantiles: never below the promised coverage, at the cost of width."""
    n, k, a = len(y), int(y.sum()), 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def poisson_exact(k, level=0.95):
    """Garwood interval for a Poisson mean: exact if counts are independent and Poisson."""
    n, s, a = len(k), int(k.sum()), 1 - level
    lo = 0.0 if s == 0 else stats.chi2.ppf(a / 2, 2 * s) / (2 * n)
    return (lo, stats.chi2.ppf(1 - a / 2, 2 * s + 2) / (2 * n))


def candidates(kind, best_family):
    """name -> interval(x, level, rng). The model-based candidate uses the family that fit your data best."""
    from .families import FAMILIES
    from .profile import supports

    fit_fn = FAMILIES[kind][best_family]
    out = {}
    if kind == "binary":
        out = {"wald": lambda x, level=0.95, rng=None: wald_proportion(x, level),
               "wilson": lambda x, level=0.95, rng=None: wilson(x, level),
               "clopper_pearson": lambda x, level=0.95, rng=None: clopper_pearson(x, level)}
    else:
        out = {"t": lambda x, level=0.95, rng=None: t_interval(x, level), "bootstrap_bca": bootstrap_bca}
        if kind == "count":
            out["poisson_exact"] = lambda x, level=0.95, rng=None: poisson_exact(x, level)
    if supports(best_family):
        out[f"profile_likelihood_{best_family}"] = profile_likelihood(fit_fn)
    return out
