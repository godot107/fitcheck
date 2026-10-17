"""Goodness of fit: AIC ranks families, but even the best one can fit badly.

- `pit`: probability integral transform u = F(x) under the fitted model. If the model is right, u is
  uniform on (0, 1). Discrete data use the randomized PIT so ties don't pile up.
- `ks_test`: Kolmogorov-Smirnov distance of the PIT from uniform, with the p-value from a parametric
  bootstrap that refits each simulated sample. The textbook KS p-value assumes known parameters and is far
  too lenient once they are fitted (the Lilliefors problem).
- `figure`: QQ plot for the plausible families and a PIT histogram for the best one.
"""
import numpy as np
from scipy import stats

ALPHA = 0.01
DISCRETE = {"poisson", "negative_binomial", "bernoulli"}


def pit(x, fit, rng):
    x = np.asarray(x)
    if fit.family in DISCRETE:
        lo, hi = fit.dist.cdf(x - 1), fit.dist.cdf(x)
        return lo + rng.random(len(x)) * (hi - lo)
    return fit.dist.cdf(x)


def ks_distance(x, fit, rng):
    return float(stats.kstest(pit(x, fit, rng), "uniform").statistic)


def ks_test(x, fit, fit_fn, rng, n_boot=200):
    d = ks_distance(x, fit, rng)
    boot = []
    for _ in range(n_boot):
        xs = fit.dist.rvs(size=len(x), random_state=rng)
        try:
            boot.append(ks_distance(xs, fit_fn(xs), rng))
        except Exception:
            continue
    p = (1 + sum(b >= d for b in boot)) / (1 + len(boot))
    return {"ks_distance": d, "p_value": float(p), "n_boot": len(boot), "poor_fit": bool(p < ALPHA)}


def figure(x, fits, path, rng):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.sort(np.asarray(x, float))
    n = len(x)
    probs = (np.arange(1, n + 1) - 0.5) / n
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    lim = [x.min(), x.max()]
    for f in fits:
        ax[0].plot(f.dist.ppf(probs), x, ".", ms=3, label=f.family)
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set(xlabel="quantile predicted by the fitted model", ylabel="observed value (sorted)",
              title="QQ plot: points on the dashed line = good fit")
    ax[0].legend()
    u = pit(x, fits[0], rng)
    ax[1].hist(u, bins=20, range=(0, 1), density=True, color="tab:gray")
    ax[1].axhline(1, color="k", ls="--", lw=1)
    ax[1].set(xlabel=f"F(x) under the fitted {fits[0].family}", ylabel="density",
              title="PIT histogram: flat = good fit\nU-shape = tails too thin, hump = too wide")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
