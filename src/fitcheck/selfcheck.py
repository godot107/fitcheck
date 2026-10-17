"""The self-check: does each interval keep its promise *for data like yours*?

Simulate many datasets of your size from the best-fitting model, where the true mean is known,
apply every candidate interval, and count how often each one catches it. Recommend the narrowest
interval whose coverage is within `tolerance` of the promised level.
"""
import numpy as np


def coverage_check(best_fit, n, intervals, level=0.95, sims=200, rng=None):
    rng = rng or np.random.default_rng()
    truth = best_fit.mean
    rows = {name: {"hits": 0, "widths": [], "failures": 0} for name in intervals}
    for _ in range(sims):
        x = best_fit.dist.rvs(size=n, random_state=rng)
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
