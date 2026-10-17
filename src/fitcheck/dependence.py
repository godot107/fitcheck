"""Are the values independent? If rows are in time order, clustered values break every interval that
assumes independence: each new value carries less new information than it seems to.

- `check`: Ljung-Box test on the autocorrelations of rank-normal scores (so skew and outliers don't drive
  it), plus the lag-1 autocorrelation and the AR(1) effective sample size n (1 - rho) / (1 + rho).
- `latent_cholesky` + `simulate_with_corr`: draws with the fitted marginal distribution *and* the data's own
  autocorrelation up to `max_lag(n)` lags (Gaussian copula; the latent correlations are the normal-score
  autocorrelations, Tukey-Hanning tapered so noisy far lags fade out). This reproduces weekly echoes and slow
  decay, which an AR(1) model misses: on ERCOT's big-miss hours AR(1) implies a 2.9x long-run variance
  inflation, the data about 5x. `simulate_like` (AR(1)) is kept for teaching examples and tests.
- Intervals that allow for dependence: `block_bootstrap` (block-bootstrap SE with a t multiplier),
  `batch_means`, `t_hac` (Newey-West long-run variance) and `t_ar1`. The self-check decides among them.
"""
import numpy as np
from scipy import stats

ALPHA = 0.01
DISCRETE_FAMILIES = {"poisson", "negative_binomial", "bernoulli"}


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


def max_lag(n):
    """Lag window for the simulation and the HAC interval: about n/10, at least 1, at most 30."""
    return int(np.clip(n // 10, 1, 30))


def _cholesky(r, n):
    from scipy.linalg import toeplitz

    K = len(r)
    taper = 0.5 * (1 + np.cos(np.pi * np.arange(1, K + 1) / (K + 1)))
    col = np.zeros(n)
    col[0] = 1.0
    col[1:K + 1] = np.clip(r * taper, -0.99, 0.99)
    c = toeplitz(col)
    w, v = np.linalg.eigh(c)
    if w.min() < 1e-8:  # clip to the nearest positive-definite correlation matrix
        c = (v * np.clip(w, 1e-8, None)) @ v.T
        d = np.sqrt(np.diag(c))
        c = c / np.outer(d, d)
    return np.linalg.cholesky(c)


def latent_cholesky(x, fit=None, rng=None, rounds=3, sims=200):
    """Cholesky factor of the tapered normal-score autocorrelation matrix (n x n), made positive definite.

    For discrete fits (counts with many ties) the copula flattens correlation, so the latent correlations are
    calibrated lag by lag until simulated data reproduce the observed normal-score autocorrelation.
    """
    n, K = len(x), max_lag(len(x))
    target = acf(normal_scores(x), K)
    latent = target.copy()
    chol = _cholesky(latent, n)
    if fit is None or fit.family not in DISCRETE_FAMILIES:
        return chol
    rng = rng or np.random.default_rng(0)
    for _ in range(rounds):
        got = np.mean([acf(normal_scores(simulate_with_corr(fit, chol, rng)), K) for _ in range(sims)], axis=0)
        ratio = np.where(np.abs(got) > 0.02, target / np.where(got == 0, 1, got), 1.0)
        latent = np.clip(latent * np.clip(ratio, 0.5, 2.0), -0.99, 0.99)
        chol = _cholesky(latent, n)
    return chol


def simulate_with_corr(fit, chol, rng):
    z = chol @ rng.standard_normal(chol.shape[0])
    return fit.dist.ppf(np.clip(stats.norm.cdf(z), 1e-12, 1 - 1e-12))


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
    """Circular block bootstrap standard error of the mean, with a t multiplier on (blocks - 1) degrees of freedom.

    Block length is twice the AR(1) Politis-White rule. A percentile block bootstrap undercovered at every block
    length tried (88-93%); the SE + t form with longer blocks reached 93-94% at about the same width.
    """
    def interval(x, level=0.95, rng=None):
        rng = rng or np.random.default_rng()
        x = np.asarray(x, float)
        n = len(x)
        L = int(np.clip(2 * block_length(n, rho), 1, max(1, n // 4)))
        k = int(np.ceil(n / L))
        idx = (rng.integers(0, n, (999, k))[:, :, None] + np.arange(L)) % n
        se = x[idx.reshape(999, -1)[:, :n]].mean(axis=1).std(ddof=1)
        h = stats.t.ppf(0.5 + level / 2, max(n // L - 1, 1)) * se
        return (x.mean() - h, x.mean() + h)
    return interval


def batch_means(x, level=0.95, rng=None, batches=10):
    """Split the series into consecutive batches; t interval on the batch averages (simulation-output analysis)."""
    m = np.array([c.mean() for c in np.array_split(np.asarray(x, float), batches)])
    h = stats.t.ppf(0.5 + level / 2, batches - 1) * m.std(ddof=1) / np.sqrt(batches)
    return (float(np.mean(x)) - h, float(np.mean(x)) + h)


def t_hac(x, level=0.95, rng=None):
    """t interval with a Newey-West (Bartlett-weighted) long-run variance over max_lag(n) lags."""
    x = np.asarray(x, float)
    n, K = len(x), max_lag(len(x))
    d = x - x.mean()
    g0 = d @ d / n
    lrv = g0 + 2 * sum((1 - k / (K + 1)) * (d[:-k] @ d[k:] / n) for k in range(1, K + 1))
    lrv = max(lrv, g0 / n)  # guard against a non-positive estimate
    df = max(n * g0 / lrv - 1, 1)
    h = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(lrv / n)
    return (x.mean() - h, x.mean() + h)


def t_ar1(x, level=0.95, rng=None):
    """t interval with the standard error inflated by sqrt((1 + rho) / (1 - rho)), rho estimated from this sample."""
    x = np.asarray(x, float)
    n = len(x)
    rho = float(np.clip(acf(x, 1)[0], -0.95, 0.95))
    se = x.std(ddof=1) / np.sqrt(n) * np.sqrt((1 + rho) / (1 - rho))
    h = stats.t.ppf(0.5 + level / 2, max(n * (1 - rho) / (1 + rho) - 1, 1)) * se
    return (x.mean() - h, x.mean() + h)


def trend_test(x, alpha=ALPHA):
    """Does the level drift? OLS slope on time with a Newey-West standard error over max_lag(n) lags and a
    t reference on n/(K+1) - 1 degrees of freedom (normal reference gave 5-8% false alarms at a nominal 1% on
    correlated series; this gives 1.5-2.8%). Used as a warning, not a gate: with a drifting level, "the mean"
    only describes the average over this particular window.

    Not used to shrink the lag window: an adaptive (Politis flat-top) window picked 2-8 lags on the demo
    series and missed the long memory that a fixed n/10 window catches.
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 20 or np.ptp(x) == 0:
        return {"tested": False, "drifting": False}
    K = max_lag(n)
    t = np.arange(n) - (n - 1) / 2
    slope = (t @ (x - x.mean())) / (t @ t)
    u = t * (x - x.mean() - slope * t)
    lrv = u @ u / n + 2 * sum((1 - k / (K + 1)) * (u[:-k] @ u[k:] / n) for k in range(1, K + 1))
    se = np.sqrt(max(n * lrv, 1e-300)) / (t @ t)
    df = max(n // (K + 1) - 1, 2)
    p = float(2 * stats.t.sf(abs(slope / se), df))
    first, second = (float(h.mean()) for h in np.array_split(x, 2))
    return {"tested": True, "change_over_window": float(slope * (n - 1)), "p_value": p,
            "first_half_mean": first, "second_half_mean": second, "drifting": bool(p < alpha)}
