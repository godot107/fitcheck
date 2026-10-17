"""The self-check: does each interval keep its promise *for data like yours*?

Simulate many datasets of your size from a fitted model, where the true mean is known, apply every
candidate interval, and count how often each one catches it. This is done under every *plausible*
family (AIC within `PLAUSIBLE_DELTA_AIC` of the best), because a model-based interval checked only
against its own model would pass by construction. An interval's grade is its worst coverage across
those models; the recommendation is the narrowest interval whose grade is within `tolerance` of the
promised level.
"""
import numpy as np

PLAUSIBLE_DELTA_AIC = 10.0
MAX_MODELS = 3


def coverage_check(best_fit, n, intervals, level=0.95, sims=200, rng=None, draw=None):
    """draw(fit, n, rng) -> one simulated dataset; independent draws from the fit by default."""
    rng = rng or np.random.default_rng()
    draw = draw or (lambda fit, n, rng: fit.dist.rvs(size=n, random_state=rng))
    truth = best_fit.mean
    rows = {name: {"hits": 0, "widths": [], "failures": 0} for name in intervals}
    for _ in range(sims):
        x = draw(best_fit, n, rng)
        for name, interval in intervals.items():
            try:
                lo, hi = interval(np.asarray(x), level, rng)
            except Exception:
                rows[name]["failures"] += 1
                continue
            rows[name]["hits"] += lo <= truth <= hi
            rows[name]["widths"].append(hi - lo)
    return {name: {"coverage": r["hits"] / max(sims - r["failures"], 1),
                   "median_width": float(np.median(r["widths"])) if r["widths"] else None,
                   "failures": r["failures"]} for name, r in rows.items()}


def recommend(check, level=0.95, tolerance=0.015):
    ok = {k: v for k, v in check.items() if v["coverage"] >= level - tolerance and v["median_width"] is not None}
    if not ok:  # nothing keeps its promise: fall back to the best coverage and say so
        return max(check, key=lambda k: check[k]["coverage"]), False
    return min(ok, key=lambda k: ok[k]["median_width"]), True


def plausible_models(fits):
    best = fits[0].aic
    return [f for f in fits if f.aic - best < PLAUSIBLE_DELTA_AIC][:MAX_MODELS]


def robust_check(fits, n, intervals, level=0.95, sims=200, rng=None, draw=None):
    """coverage_check under each plausible model; summary = worst coverage, width under the best model."""
    per_model = {f.family: coverage_check(f, n, intervals, level, sims, rng, draw) for f in plausible_models(fits)}
    best = fits[0].family
    summary = {name: {"coverage": min(m[name]["coverage"] for m in per_model.values()),
                      "worst_model": min(per_model, key=lambda fam: per_model[fam][name]["coverage"]),
                      "median_width": per_model[best][name]["median_width"],
                      "failures": sum(m[name]["failures"] for m in per_model.values())}
               for name in intervals}
    return summary, per_model
