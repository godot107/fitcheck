# TODO

Status 2026-10-17: items 1-8 done, dependence follow-ups done; 17 tests pass; PRIVATE godot107/fitcheck; Trello #105.

1. [x] Profile-likelihood interval for the family mean (replaced the parametric percentile bootstrap); self-check
       grades each interval by its worst coverage across all plausible families
2. [x] Dependence check (Ljung-Box on normal scores) + block bootstrap + AR(1)-adjusted t; copula self-check
       - [x] longer-range dependence: self-check simulates the data's own ACF (weekly echoes, slow decay), discrete calibration
       - [x] better block interval (SE + t, 2x length), batch means, Newey-West; 1000 sims + MC SE in the report
       - [x] trend test (warning tier in report and app); adaptive lag window tried and rejected (see CLAUDE.md)
       - [ ] cycles longer than n/10 lags are not modelled (would need e.g. a seasonal model; out of scope for now)
3. [x] Goodness of fit beyond AIC: bootstrap KS on the PIT, QQ + PIT figure, poor-fit warning
4. [x] Energy demo: EIA-930 ERCOT 2024 day-ahead forecast bias + big-miss hours (demos/energy.py)
       - [x] weekly seasonality in the self-check (covered by the empirical-ACF simulation)
5. [x] Executed notebooks/walkthrough.ipynb + blog.md (general audience)
6. [x] Dash app (app/app.py): upload CSV or example -> recommendation, coverage dot plot, fit figure, report
7. [x] Speed: sufficient-statistic logliks (18x on the profile interval); sims parallel in seeded chunks
8. [x] PRIVATE on GitHub for now; CI runs pytest on push (.github/workflows/tests.yml)
