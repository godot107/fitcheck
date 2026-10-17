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
```

## Pipeline (src/fitcheck)

1. `families.py`: infer the kind of data (binary / count / positive / real), fit each family by MLE, rank by AIC.
2. `intervals.py`: candidate intervals per kind (t, BCa bootstrap, model-based parametric bootstrap from the best
   family; Wilson/Clopper-Pearson/Wald (clipped to [0, 1]) for proportions; Garwood exact for Poisson counts).
3. `selfcheck.py`: simulate `sims` datasets of the same n from the best fit (true mean known), score coverage and
   median width; `recommend` = narrowest with coverage >= level - 0.015, else best coverage flagged `keeps_promise: False`.
4. `pipeline.analyze()` returns one JSON-able dict; `report.to_markdown` renders the plain-language report; `cli.py`.

## Key decisions

- Self-contained (no import from stats-lab) so it can be published alone; stats-lab is where each method is justified.
- The self-check assumes the best-fitting family is the truth and values are independent; the report says so.
- Coverage from 200 sims has a standard error of about 1.5 points; the tolerance (0.015) is about one SE.
- Model-based interval is a parametric percentile bootstrap (simple, general); it undercovers on small skewed samples
  (88% at lognormal sigma 1.5, n=100). A profile-likelihood interval for the mean is the planned replacement (TODO).
- Docs for a general audience; executed walkthrough notebook to come (TODO).
