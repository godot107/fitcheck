"""The self-check: does each interval keep its promise *for data like yours*?

Simulate many datasets of your size from a fitted model, where the true mean is known, apply every
candidate interval, and count how often each one catches it. This is done under every *plausible*
family (AIC within `PLAUSIBLE_DELTA_AIC` of the best), because a model-based interval checked only
against its own model would pass by construction. An interval's grade is its worst coverage across
those models; the recommendation is the narrowest interval whose grade is within `tolerance` of the
promised level.
"""
import multiprocessing as mp
import os

import numpy as np

PLAUSIBLE_DELTA_AIC = 10.0
MAX_MODELS = 3


CHUNKS = 8  # simulations are split into this many seeded chunks, so results don't depend on n_jobs
_JOB = {}   # read by forked workers (closures can't be pickled, but fork copies memory)


def _run_chunk(args):
    seed, size = args
    fit, n, intervals, level, draw = _JOB["job"]
    rng = np.random.default_rng(seed)
    truth = fit.mean
    rows = {name: {"hits": 0, "widths": [], "failures": 0} for name in intervals}
    for _ in range(size):
        x = np.asarray(draw(fit, n, rng))
        for name, interval in intervals.items():
            try:
                lo, hi = interval(x, level, rng)
            except Exception:
                rows[name]["failures"] += 1
                continue
            rows[name]["hits"] += lo <= truth <= hi
            rows[name]["widths"].append(hi - lo)
    return rows


def coverage_check(best_fit, n, intervals, level=0.95, sims=1000, rng=None, draw=None, n_jobs=None):
    """draw(fit, n, rng) -> one simulated dataset; independent draws from the fit by default.

    n_jobs: worker processes (default min(CHUNKS, cpu count)); 1 runs in-process. Same results either way.
    """
    rng = rng or np.random.default_rng()
    draw = draw or (lambda fit, n, rng: fit.dist.rvs(size=n, random_state=rng))
    seeds = rng.integers(0, 2**63 - 1, CHUNKS)
    sizes = [len(c) for c in np.array_split(np.arange(sims), CHUNKS)]
    tasks = [(int(s), z) for s, z in zip(seeds, sizes) if z > 0]
    n_jobs = n_jobs or min(CHUNKS, os.cpu_count() or 1)
    _JOB["job"] = (best_fit, n, intervals, level, draw)
    try:
        if n_jobs == 1 or len(tasks) == 1:
            parts = [_run_chunk(t) for t in tasks]
        else:
            with mp.get_context("fork").Pool(min(n_jobs, len(tasks))) as pool:
                parts = pool.map(_run_chunk, tasks)
    finally:
        _JOB.clear()
    out = {}
    for name in intervals:
        hits = sum(p[name]["hits"] for p in parts)
        fails = sum(p[name]["failures"] for p in parts)
        widths = [w for p in parts for w in p[name]["widths"]]
        m = max(sims - fails, 1)
        c = hits / m
        out[name] = {"coverage": c, "mc_se": float(np.sqrt(c * (1 - c) / m)),  # simulation noise in the coverage
                     "median_width": float(np.median(widths)) if widths else None, "failures": fails}
    return out


def recommend(check, level=0.95, tolerance=0.015):
    ok = {k: v for k, v in check.items() if v["coverage"] >= level - tolerance and v["median_width"] is not None}
    if not ok:  # nothing keeps its promise: fall back to the best coverage and say so
        return max(check, key=lambda k: check[k]["coverage"]), False
    return min(ok, key=lambda k: ok[k]["median_width"]), True


def plausible_models(fits):
    best = fits[0].aic
    return [f for f in fits if f.aic - best < PLAUSIBLE_DELTA_AIC][:MAX_MODELS]


def robust_check(fits, n, intervals, level=0.95, sims=1000, rng=None, draw=None, n_jobs=None):
    """coverage_check under each plausible model; summary = worst coverage, width under the best model."""
    per_model = {f.family: coverage_check(f, n, intervals, level, sims, rng, draw, n_jobs) for f in plausible_models(fits)}
    best = fits[0].family
    summary = {name: {"coverage": min(m[name]["coverage"] for m in per_model.values()),
                      "mc_se": max(m[name]["mc_se"] for m in per_model.values()),
                      "worst_model": min(per_model, key=lambda fam: per_model[fam][name]["coverage"]),
                      "median_width": per_model[best][name]["median_width"],
                      "failures": sum(m[name]["failures"] for m in per_model.values())}
               for name in intervals}
    return summary, per_model
