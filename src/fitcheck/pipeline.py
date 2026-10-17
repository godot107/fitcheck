"""analyze(x): fit -> intervals on your data -> self-check -> recommendation, as one JSON-able dict."""
import numpy as np

from . import dependence, gof
from .families import FAMILIES

from .families import fit_all, infer_kind
from .intervals import candidates
from .selfcheck import plausible_models, recommend, robust_check


def analyze(x, kind=None, level=0.95, sims=1000, seed=0, ordered=True, figure_path=None, n_jobs=None):
    """ordered=True means rows are in a meaningful (e.g. time) order, so dependence can be checked."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    kind = kind or infer_kind(x)
    if kind in ("count", "binary"):
        x = x.astype(int)
    rng = np.random.default_rng(seed)
    fits = fit_all(x, kind)
    best = fits[0]
    intervals = candidates(kind, best.family)
    fit_check = gof.ks_test(x, best, FAMILIES[kind][best.family], rng) if kind != "binary" else {"tested": False}
    figure = gof.figure(x, plausible_models(fits), figure_path, rng) if figure_path and kind != "binary" else None
    dep = dependence.check(x) if ordered and kind != "binary" else {"tested": False, "dependent": False,
                                                                     "reason": "rows not ordered" if not ordered else "binary data"}
    trend = dependence.trend_test(x) if ordered and kind != "binary" else {"tested": False, "drifting": False}
    draw = None
    if dep["dependent"]:
        rho = dep["lag1_autocorrelation"]
        intervals["block_bootstrap"] = dependence.block_bootstrap(rho)
        intervals["batch_means"] = dependence.batch_means
        intervals["t_newey_west"] = dependence.t_hac
        intervals["t_ar1_adjusted"] = dependence.t_ar1
        chol = dependence.latent_cholesky(x, best, rng)
        draw = lambda fit, n, rng: dependence.simulate_with_corr(fit, chol, rng)
    on_data = {name: [float(v) for v in f(x, level, rng)] for name, f in intervals.items()}
    check, per_model = robust_check(fits, len(x), intervals, level, sims, rng, draw, n_jobs)
    choice, keeps_promise = recommend(check, level)
    return {
        "n": int(len(x)), "kind": kind, "sample_mean": float(x.mean()),
        "fits": [{"family": f.family, "aic": f.aic, "delta_aic": f.aic - best.aic,
                  "params": {k: float(v) for k, v in f.params.items()}} for f in fits],
        "best_family": best.family,
        "goodness_of_fit": fit_check,
        "figure": figure,
        "dependence": dep,
        "trend": trend,
        "intervals_on_your_data": on_data,
        "self_check": {"models": list(per_model), "sims": sims, "results": check, "per_model": per_model},
        "recommended": {"interval": choice, "range": on_data[choice], "keeps_promise": keeps_promise,
                        "level_stable": not trend["drifting"]},
    }
