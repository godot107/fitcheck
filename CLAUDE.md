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
PYTHONPATH=src python notebooks/build_walkthrough.py && PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb   # ~1 min
```

## Pipeline (src/fitcheck)

1. `families.py`: infer the kind of data (binary / count / positive / real), fit each family by MLE, rank by AIC.
2. `intervals.py`: candidate intervals per kind (t, BCa bootstrap; Wilson/Clopper-Pearson/Wald (clipped to [0, 1]) for
   proportions; Garwood exact for Poisson counts) plus `profile_likelihood_<best family>` from `profile.py`.
3. `profile.py`: each family rewritten as (mean, nuisance); profile CI for the mean (inner Nelder-Mead over nuisance,
   brentq for the edges; MLE of the mean = fitted dist mean by invariance). Boundary MLEs (0 events) are one-sided.
4. `selfcheck.py`: simulate `sims` datasets of the same n from **every plausible family** (delta AIC < 10, max 3),
   score coverage and median width; grade = worst coverage across those models (so a model-based interval can't pass
   just by being checked against its own model); `recommend` = narrowest with grade >= level - 0.015, else best
   grade flagged `keeps_promise: False`.
5. `dependence.py`: Ljung-Box on rank-normal scores (alpha 0.01; 1.3% false alarms on iid), lag-1 rho, AR(1) effective n.
   If dependent: add `block_bootstrap` (circular, Politis-White AR(1) block length) and `t_ar1_adjusted`, and the
   self-check draws via a Gaussian copula (fitted marginal + latent AR(1) with the observed rho). `--unordered` skips it.
6. `gof.py`: absolute fit check for the best family. KS distance of the (randomized, for counts) PIT from uniform, p-value
   by parametric bootstrap with refits (200). Naive KS with fitted params is far too lenient: 0.3% vs 6% rejections at
   0.05 on correctly specified gamma data. QQ (plausible families) + PIT histogram figure next to the report.
7. `pipeline.analyze()` returns one JSON-able dict; `report.to_markdown` renders the plain-language report; `cli.py`
   (`--out x.md` also writes x.json and x.png).

## Key decisions

- Self-contained (no import from stats-lab) so it can be published alone; stats-lab is where each method is justified.
- The self-check assumes a plausible family is the truth and at most AR(1)-like dependence; the report says so.
- Earthquake gaps: rho 0.20, Ljung-Box p 7e-10, n_eff 614 of 919; t/BCa/profile drop to 88-89%, t_ar1 holds 95.5%.
  On AR(1) rho 0.6, n=200: t 72%, block bootstrap 90%, t_ar1 94%.
- Coverage from 200 sims has a standard error of about 1.5 points; the tolerance (0.015) is about one SE.
- The model-based interval is profile likelihood. It replaced a parametric percentile bootstrap, which undercovered on small
  skewed samples (88% vs profile 94.5% at lognormal sigma 1.5, n=100) and cost 200 refits per interval.
- For rare binary events the profile (likelihood-ratio) interval matched Clopper-Pearson's 98.3% coverage at 1/50
  while being 20% narrower, so it can legitimately win the recommendation.
- Earthquake gaps GOF: gamma KS p = 0.025 (not flagged at 0.01); QQ shows gamma's far tail heavier than observed.
- Energy demo (EIA-930 BALANCE half-year CSVs, ~43 MB each; `--raw-dir` reuses grid-mining's copies, else downloads to
  data/eia930). UTC days, complete 24-h days only. ERCOT 2024: error +0.45%, rho 0.44, n_eff 144/365; t 80%,
  t_ar1 94.5% -> +0.11..+0.79%. Miss hours (>5%): NB beats Poisson by 1177 AIC; poisson_exact covers 32.5%;
  block bootstrap 94.5% -> 1.15..2.41 h/day.
- Student t profile: df = 1 + exp(nu) keeps the mean defined; 94.5% coverage iid (df 4, n 80).
- Docs for a general audience: README, blog.md, executed notebooks/walkthrough.ipynb (live simulated cases + saved demo
  reports; run both demos first). nbconvert needs `PYTHONPATH=$PWD/src` (kernel cwd is notebooks/).
