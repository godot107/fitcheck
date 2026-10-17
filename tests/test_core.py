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
    assert r["recommended"]["interval"] in {"wilson", "clopper_pearson", "profile_likelihood_bernoulli"} and r["recommended"]["keeps_promise"]


def test_analyze_end_to_end_on_skewed_positive_data():
    x = np.random.default_rng(2).lognormal(0, 1.5, 40)
    r = analyze(x, sims=20, seed=0)
    assert r["kind"] == "positive" and r["best_family"] in {"lognormal", "weibull", "gamma"}
    assert {"t", "bootstrap_bca"} <= set(r["intervals_on_your_data"])
    assert any(k.startswith("profile_likelihood_") for k in r["intervals_on_your_data"])


def test_profile_interval_edge_cases_match_closed_forms():
    from fitcheck.profile import profile_mean_interval

    cut = stats.chi2.ppf(0.95, 1) / 2
    y = np.zeros(50, int)
    assert profile_mean_interval(y, fit_all(y, "binary")[0]) == pytest.approx((0.0, 1 - np.exp(-cut / 50)))
    k = np.zeros(10, int)
    pois = next(f for f in fit_all(k, "count") if f.family == "poisson")
    assert profile_mean_interval(k, pois) == pytest.approx((0.0, cut / 10))


def test_profile_interval_covers_skewed_mean_where_t_fails():
    from fitcheck.profile import profile_mean_interval

    rng = np.random.default_rng(7)
    truth, hits_p, hits_t, sims = np.exp(1.5**2 / 2), 0, 0, 300
    for _ in range(sims):
        x = rng.lognormal(0, 1.5, 30)
        fit = next(f for f in fit_all(x, "positive") if f.family == "lognormal")
        lo, hi = profile_mean_interval(x, fit)
        hits_p += lo <= truth <= hi
        lo, hi = stats.t.interval(0.95, 29, x.mean(), stats.sem(x))
        hits_t += lo <= truth <= hi
    assert hits_p / sims > 0.92 and hits_t / sims < 0.85


def test_self_check_grades_by_worst_plausible_model():
    from fitcheck.selfcheck import robust_check

    x = np.random.default_rng(8).gamma(2.0, 3.0, 25)  # small n: several positive families stay plausible
    fits = fit_all(x, "positive")
    summary, per_model = robust_check(fits, len(x), {"t": lambda x, level=0.95, rng=None: stats.t.interval(
        level, len(x) - 1, x.mean(), stats.sem(x))}, sims=50, rng=np.random.default_rng(0))
    assert len(per_model) >= 2
    assert summary["t"]["coverage"] == min(m["t"]["coverage"] for m in per_model.values())


def test_dependence_check_flags_ar_data_and_not_iid():
    from fitcheck import dependence

    rng = np.random.default_rng(9)
    assert not dependence.check(rng.gamma(2, 3, 300))["dependent"]
    fit = next(f for f in fit_all(rng.gamma(2, 3, 2000), "positive") if f.family == "gamma")
    dep = dependence.check(dependence.simulate_like(fit, 300, 0.6, rng))
    assert dep["dependent"] and 0.45 < dep["lag1_autocorrelation"] < 0.75


def test_dependent_data_add_dependence_aware_intervals_and_t_fails():
    from fitcheck import dependence

    rng = np.random.default_rng(10)
    fit = next(f for f in fit_all(rng.gamma(2, 3, 2000), "positive") if f.family == "gamma")
    r = analyze(dependence.simulate_like(fit, 200, 0.6, rng), sims=60, seed=0)
    res = r["self_check"]["results"]
    assert r["dependence"]["dependent"] and {"block_bootstrap", "t_ar1_adjusted"} <= set(res)
    assert res["t"]["coverage"] < 0.85 and r["recommended"]["interval"] != "t"
    assert not analyze(dependence.simulate_like(fit, 200, 0.6, rng), sims=5, ordered=False)["dependence"]["tested"]


def test_goodness_of_fit_flags_wrong_family_and_naive_ks_would_not():
    from fitcheck import gof
    from fitcheck.families import FAMILIES

    rng = np.random.default_rng(11)
    k = rng.negative_binomial(2, 0.2, 300)
    pois = next(f for f in fit_all(k, "count") if f.family == "poisson")
    assert gof.ks_test(k, pois, FAMILIES["count"]["poisson"], rng, n_boot=100)["poor_fit"]
    x = rng.gamma(2, 3, 150)
    gam = next(f for f in fit_all(x, "positive") if f.family == "gamma")
    assert not gof.ks_test(x, gam, FAMILIES["positive"]["gamma"], rng, n_boot=100)["poor_fit"]


def test_report_includes_fit_check_and_figure(tmp_path):
    from fitcheck.report import to_markdown

    x = np.random.default_rng(12).gamma(2, 3, 80)
    r = analyze(x, sims=10, figure_path=tmp_path / "f.png")
    md = to_markdown(r)
    assert (tmp_path / "f.png").exists() and "Kolmogorov-Smirnov" in md and "![QQ plot" in md
