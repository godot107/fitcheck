# TODO

Status 2026-10-17: scaffolded. The pipeline runs end to end (fit -> intervals -> self-check -> recommend -> report),
6 tests pass, and the earthquake demo works.

1. [ ] Profile-likelihood interval for the family mean (replaces/joins the parametric percentile bootstrap,
       which undercovers on small skewed samples); see stats-lab lesson 5
2. [x] Dependence check (Ljung-Box on normal scores) + block bootstrap + AR(1)-adjusted t; copula self-check
       - [ ] later: seasonality/trend (longer-range dependence) and a better block-length rule (block bootstrap undercovers at 90-93%)
3. [ ] Goodness of fit beyond AIC: QQ plot + PIT histogram in the report (figures), warn when even the best fit is poor
4. [ ] Second demo on energy data (e.g. EIA-930 hourly demand forecast errors from grid-mining, or outage durations)
5. [ ] Executed notebooks/walkthrough.ipynb + blog.md (general audience)
6. [ ] Optional UI: small Dash app (upload CSV -> report), matching ab-lab's stack
7. [ ] Speed: vectorize the self-check for closed-form families; parallelize sims
8. [ ] Decide public/private; remote + CI (pytest)
