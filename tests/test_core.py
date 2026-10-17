import numpy as np
import pytest
from scipy import stats

from fitcheck import analyze
from fitcheck.families import fit_all, infer_kind
from fitcheck.intervals import clopper_pearson, poisson_exact, wilson
from fitcheck.selfcheck import recommend


def test_infer_kind():
    assert infer_kind([0, 1, 1, 0]) == "binary"
    assert infer_kind([0, 3, 7]) == "count"
    assert infer_kind([0.5, 2.1]) == "positive"
    assert infer_kind([-1.2, 3.0]) == "real"


def test_mle_picks_the_true_family_on_large_samples():
    rng = np.random.default_rng(0)
    assert fit_all(rng.weibull(0.7, 3000) * 5, "positive")[0].family == "weibull"
    assert fit_all(rng.lognormal(0, 1, 3000), "positive")[0].family == "lognormal"
    k = stats.nbinom(2, 0.2).rvs(2000, random_state=rng)
    assert fit_all(k, "count")[0].family == "negative_binomial"


def test_interval_formulas_match_scipy():
    y = np.array([1] * 3 + [0] * 37)
    ref = stats.binomtest(3, 40).proportion_ci(method="wilson")
    assert wilson(y) == pytest.approx((ref.low, ref.high))
    ref = stats.binomtest(3, 40).proportion_ci(method="exact")
    assert clopper_pearson(y) == pytest.approx((ref.low, ref.high))
    lo, hi = poisson_exact(np.array([0, 1, 0, 2]))
    assert lo == pytest.approx(stats.chi2.ppf(0.025, 6) / 8) and hi == pytest.approx(stats.chi2.ppf(0.975, 8) / 8)


def test_recommend_prefers_narrowest_interval_that_keeps_promise():
    check = {"a": {"coverage": 0.80, "median_width": 1.0}, "b": {"coverage": 0.95, "median_width": 2.0},
             "c": {"coverage": 0.99, "median_width": 3.0}}
    assert recommend(check) == ("b", True)
    assert recommend({"a": {"coverage": 0.8, "median_width": 1.0}}) == ("a", False)


def test_rare_event_proportion_self_check_rejects_wald():
    y = np.zeros(50, int)
    y[:1] = 1
    r = analyze(y, sims=400, seed=1)
    res = r["self_check"]["results"]
    assert res["wald"]["coverage"] < 0.9
    assert r["recommended"]["interval"] in {"wilson", "clopper_pearson"} and r["recommended"]["keeps_promise"]


def test_analyze_end_to_end_on_skewed_positive_data():
    x = np.random.default_rng(2).lognormal(0, 1.5, 40)
    r = analyze(x, sims=20, seed=0)
    assert r["kind"] == "positive" and r["best_family"] in {"lognormal", "weibull", "gamma"}
    assert set(r["intervals_on_your_data"]) == {"t", "bootstrap_bca", "model_based"}
