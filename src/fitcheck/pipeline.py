"""analyze(x): fit -> intervals on your data -> self-check -> recommendation, as one JSON-able dict."""
import numpy as np

from .families import FAMILIES, fit_all, infer_kind
from .intervals import candidates
from .selfcheck import coverage_check, recommend


def analyze(x, kind=None, level=0.95, sims=200, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    kind = kind or infer_kind(x)
    if kind in ("count", "binary"):
        x = x.astype(int)
    rng = np.random.default_rng(seed)
    fits = fit_all(x, kind)
    best = fits[0]
    fit_fn = FAMILIES[kind][best.family]
    intervals = candidates(kind, fit_fn)
    on_data = {name: [float(v) for v in f(x, level, rng)] for name, f in intervals.items()}
    check = coverage_check(best, len(x), intervals, level, sims, rng)
    choice, keeps_promise = recommend(check, level)
    return {
        "n": int(len(x)), "kind": kind, "sample_mean": float(x.mean()),
        "fits": [{"family": f.family, "aic": f.aic, "delta_aic": f.aic - best.aic,
                  "params": {k: float(v) for k, v in f.params.items()}} for f in fits],
        "best_family": best.family,
        "intervals_on_your_data": on_data,
        "self_check": {"assumed_model": best.family, "sims": sims, "results": check},
        "recommended": {"interval": choice, "range": on_data[choice], "keeps_promise": keeps_promise},
    }
