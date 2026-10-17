# fitcheck

Applied companion to `../stats-lab` (the lessons). **Give it a column of numbers; it fits candidate
distributions by maximum likelihood, computes several 95% intervals for the mean/rate/proportion, then
checks by simulation whether each interval actually keeps its 95% promise for data like yours,** and
recommends the narrowest one that does (or says that none does).

## Run

```bash
source ../../.venv/bin/activate          # shared workspace venv; CPU only
pytest -q
PYTHONPATH=src python -m fitcheck some.csv --column col [--kind positive|real|count|binary] [--sims 200] [--out reports/x.md]
PYTHONPATH=src python demos/earthquakes.py      # USGS M6.5+ gaps -> reports/earthquake_gaps.md (~30 s)
PYTHONPATH=src python demos/energy.py --raw-dir ../grid-mining/data/raw   # EIA-930 ERCOT 2024 forecast error + miss hours (~90 s)
PYTHONPATH=src python app/app.py   # Dash UI at http://127.0.0.1:8050 (pip install -r requirements-app.txt); local only
PYTHONPATH=src python notebooks/build_walkthrough.py && PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb   # ~1 min
```

## Pipeline (src/fitcheck)

1. `families.py`: infer the kind of data (binary / count / positive / real), fit each family by MLE, rank by AIC.
2. `intervals.py`: candidate intervals per kind (t, BCa bootstrap; Wilson/Clopper-Pearson/Wald (clipped to [0, 1]) for
   proportions; Garwood exact for Poisson counts) plus `profile_likelihood_<best family>` from `profile.py`.
3. `profile.py`: each family rewritten as (mean, nuisance) as a factory data -> loglik(m, nu), using sufficient
   statistics where they exist (O(1) per evaluation) and hand-written log-densities otherwise (all tested against
   scipy). Inner 1-D Brent / Nelder-Mead over nuisance, brentq for the edges; MLE of the mean = fitted dist mean by
   invariance. Boundary MLEs (0 events) are one-sided (xlogy keeps 0*log 0 = 0).
4. `selfcheck.py`: simulate `sims` (default 1000) datasets of the same n from **every plausible family** (delta AIC < 10,
   max 3), score coverage (+ Monte Carlo SE) and median width. Sims run in 8 fixed seeded chunks on forked workers
   (results identical for any n_jobs; closures reach workers via the module-level `_JOB` + fork); grade = worst coverage across those models (so a model-based interval can't pass
   just by being checked against its own model); `recommend` = narrowest with grade >= level - 0.015, else best
   grade flagged `keeps_promise: False`.
5. `dependence.py`: Ljung-Box on rank-normal scores (alpha 0.01; 1.3% false alarms on iid), lag-1 rho, AR(1) effective n.
   If dependent, the self-check draws via a Gaussian copula: fitted marginal + latent Gaussian whose correlations are
   the data's normal-score ACF up to max_lag = clip(n//10, 1, 30), Tukey-Hanning tapered, PSD-clipped, Cholesky once
   per analysis. For discrete fits the latent ACF is calibrated (3 rounds x 200 sims) because ties flatten it.
   Candidates added: `block_bootstrap` (block-bootstrap SE + t(blocks-1), block = 2x PW AR(1) rule), `batch_means`
   (10 batches), `t_newey_west` (Bartlett, max_lag), `t_ar1_adjusted`. `--unordered` skips it.
6. `gof.py`: absolute fit check for the best family. KS distance of the (randomized, for counts) PIT from uniform, p-value
   by parametric bootstrap with refits (200). Naive KS with fitted params is far too lenient: 0.3% vs 6% rejections at
   0.05 on correctly specified gamma data. QQ (plausible families) + PIT histogram figure next to the report.
7. `pipeline.analyze()` returns one JSON-able dict; `report.to_markdown` renders the plain-language report; `cli.py`
   (`--out x.md` also writes x.json and x.png).

## Key decisions

- Self-contained (no import from stats-lab) so it can be published alone; stats-lab is where each method is justified.
- The self-check assumes a plausible family is the truth and that the ACF up to max_lag describes the dependence.
- **Why 1000 sims:** at 200 sims the coverage SE is ~2.1 points at 90%, so a 90% interval passed the 93.5% bar by luck
  (earthquake t: true 90.4% from 2000 sims, reported 88-94.5% across seeds). At 1000 sims SE ~0.7-1.0; reports show ±.
- **Why not AR(1) simulation:** ERCOT miss hours have long memory (lag-7 ACF 0.10 vs AR(1)-implied 0.007); AR(1) sims
  implied 2.2x variance inflation, the empirical-ACF sims 5.3x (AR(p) estimates 4.8-5.9). Under AR(1) sims the block
  bootstrap looked like 94.5%; under the real pattern nothing passes (best batch means 88.9%; even 3 batches 92.5%).
- Trend: `dependence.trend_test` (OLS slope, Newey-West SE over max_lag, t ref df n/(K+1)-1; 1.5-2.8% false alarms at
  1% on AR data, normal ref 5-8%; power 59% for a 1-SD drift at AR 0.6, n 365). A warning tier (p<0.01 "drifts",
  p<0.10 "possibly"), `recommended.level_stable`; not simulated. ERCOT miss hours: halves 2.39 vs 1.08, p 0.067.
- Lag window stays fixed at clip(n//10,1,30): Politis flat-top picked 2-8 lags on the demos and would miss the long
  memory (lag 7-14 ACF ~0.1 each, under the 0.17 per-lag threshold, but they add up).
- Block bootstrap: percentile form undercovered at every block length (88-93%); SE + t(blocks-1) with 2x length 93-94%.
- Speed (lognormal n=100, 100 sims): 16 s -> 0.9 s from sufficient stats; demos 29 s -> ~20 s and 90 s -> 31 s
  even with 5x more sims and the n x n copula. Tests ~11 s.
- Results (1000 sims): earthquake gaps iid intervals 87%, block bootstrap 93.6% -> 7.22-8.66 days; ERCOT error t 79%,
  block bootstrap 94.6% -> +0.12..+0.77%; miss hours t 60%, poisson_exact 23%, no interval passes (batch means 88.9%).
- The model-based interval is profile likelihood. It replaced a parametric percentile bootstrap, which undercovered on small
  skewed samples (88% vs profile 94.5% at lognormal sigma 1.5, n=100) and cost 200 refits per interval.
- For rare binary events the profile (likelihood-ratio) interval matched Clopper-Pearson's 98.3% coverage at 1/50
  while being 20% narrower, so it can legitimately win the recommendation.
- Earthquake gaps GOF: gamma KS p = 0.025 (not flagged at 0.01); QQ shows gamma's far tail heavier than observed.
- Energy demo (EIA-930 BALANCE half-year CSVs, ~43 MB each; `--raw-dir` reuses grid-mining's copies, else downloads to
  data/eia930). UTC days, complete 24-h days only. ERCOT 2024: error +0.45%, rho 0.44. Miss hours (>5%): NB beats
  Poisson by 1177 AIC. (Coverage numbers: see "Results" above.)
- Student t profile: df = 1 + exp(nu) keeps the mean defined; 94.5% coverage iid (df 4, n 80).
- Dash app (app/app.py): upload or example -> analyze -> hero number, coverage dot plot (zoomed axis, so dots not bars;
  ✓/✗ labels past the whiskers, 95% and 93.5% reference lines, hover with ± and width), fit PNG, report markdown.
  Reference data-viz palette, slot-1 blue only. Not deployed.
- Docs for a general audience: README, blog.md, executed notebooks/walkthrough.ipynb (live simulated cases + saved demo
  reports; run both demos first). nbconvert needs `PYTHONPATH=$PWD/src` (kernel cwd is notebooks/).
