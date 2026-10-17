"""Are the values independent? If rows are in time order, clustered values break every interval that
assumes independence: each new value carries less new information than it seems to.

- `check`: Ljung-Box test on the autocorrelations of rank-normal scores (so skew and outliers don't drive
  it), plus the lag-1 autocorrelation and the AR(1) effective sample size n (1 - rho) / (1 + rho).
- `simulate_like`: draws with the fitted marginal distribution *and* the observed lag-1 dependence
  (Gaussian copula with an AR(1) latent series), used by the self-check when the data are dependent.
- `block_bootstrap` and `t_ar1`: candidate intervals that allow for dependence.
"""
import numpy as np
from scipy import stats

ALPHA = 0.01


def normal_scores(x):
    return stats.norm.ppf(stats.rankdata(x) / (len(x) + 1))


def acf(z, nlags):
    z = np.asarray(z, float) - np.mean(z)
    denom = np.dot(z, z)
    return np.array([np.dot(z[:-k], z[k:]) / denom for k in range(1, nlags + 1)])


def ljung_box(z, lags):
    n = len(z)
    r = acf(z, lags)
    q = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, lags + 1)))
    return float(q), float(stats.chi2.sf(q, lags))


def check(x, alpha=ALPHA):
    x = np.asarray(x, float)
    n = len(x)
    if n < 20 or np.ptp(x) == 0:
        return {"tested": False, "dependent": False, "reason": "too few values or no variation"}
    z = normal_scores(x)
    lags = int(min(10, n // 5))
    q, p = ljung_box(z, lags)
    rho = float(acf(z, 1)[0])
    return {"tested": True, "lags": lags, "ljung_box_q": q, "p_value": p, "lag1_autocorrelation": rho,
            "effective_n_ar1": float(n * (1 - rho) / (1 + rho)) if rho > -1 else float(n),
            "dependent": bool(p < alpha)}


def simulate_like(fit, n, phi, rng):
    """Marginal = the fitted distribution; dependence = latent Gaussian AR(1) with coefficient phi."""
    phi = float(np.clip(phi, -0.95, 0.95))
    e = rng.standard_normal(n)
    z = np.empty(n)
    z[0] = e[0]
    s = np.sqrt(1 - phi**2)
    for i in range(1, n):
        z[i] = phi * z[i - 1] + s * e[i]
    u = np.clip(stats.norm.cdf(z), 1e-12, 1 - 1e-12)
    return fit.dist.ppf(u)


def block_length(n, rho):
    """AR(1) rule of thumb for the mean (Politis-White form): (2|rho| / (1 - rho^2))^(2/3) n^(1/3)."""
    rho = min(abs(rho), 0.95)
    return int(np.clip(round((2 * rho / (1 - rho**2)) ** (2 / 3) * n ** (1 / 3)), 1, max(1, n // 4)))


def block_bootstrap(rho):
    """Circular block bootstrap of the mean: resample runs of neighbours so clusters stay together."""
    def interval(x, level=0.95, rng=None):
        rng = rng or np.random.default_rng()
        x = np.asarray(x, float)
        n = len(x)
        L = block_length(n, rho)
        k = int(np.ceil(n / L))
        starts = rng.integers(0, n, (999, k))
        idx = (starts[:, :, None] + np.arange(L)) % n
        means = x[idx.reshape(999, -1)[:, :n]].mean(axis=1)
        a = (1 - level) / 2
        return tuple(np.quantile(means, [a, 1 - a]))
    return interval


def t_ar1(x, level=0.95, rng=None):
    """t interval with the standard error inflated by sqrt((1 + rho) / (1 - rho)), rho estimated from this sample."""
    x = np.asarray(x, float)
    n = len(x)
    rho = float(np.clip(acf(x, 1)[0], -0.95, 0.95))
    se = x.std(ddof=1) / np.sqrt(n) * np.sqrt((1 + rho) / (1 - rho))
    h = stats.t.ppf(0.5 + level / 2, max(n * (1 - rho) / (1 + rho) - 1, 1)) * se
    return (x.mean() - h, x.mean() + h)
