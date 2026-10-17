# TODO

Status 2026-10-17: scaffolded. The pipeline runs end to end (fit -> intervals -> self-check -> recommend -> report),
6 tests pass, and the earthquake demo works.

1. [ ] Profile-likelihood interval for the family mean (replaces/joins the parametric percentile bootstrap,
       which undercovers on small skewed samples); see stats-lab lesson 5
2. [x] Dependence check (Ljung-Box on normal scores) + block bootstrap + AR(1)-adjusted t; copula self-check
       - [ ] later: seasonality/trend (longer-range dependence) and a better block-length rule (block bootstrap undercovers at 90-93%)
3. [x] Goodness of fit beyond AIC: bootstrap KS on the PIT, QQ + PIT figure, poor-fit warning
4. [x] Energy demo: EIA-930 ERCOT 2024 day-ahead forecast bias + big-miss hours (demos/energy.py)
       - [ ] later: weekly seasonality in the self-check (Ljung-Box flags lags up to 10; simulation only has AR(1))
5. [ ] Executed notebooks/walkthrough.ipynb + blog.md (general audience)
6. [ ] Optional UI: small Dash app (upload CSV -> report), matching ab-lab's stack
7. [ ] Speed: vectorize the self-check for closed-form families; parallelize sims
8. [ ] Decide public/private; remote + CI (pytest)
