# fitcheck: error bars you can check

Most tools print a 95% confidence interval and move on. But "95%" is a promise: the method should
catch the true value 95% of the time. Whether it does depends on your data. For small, skewed or
rare-event data, the usual formulas can quietly deliver 65-85% instead. The companion lab,
[stats-lab](https://github.com/godot107/stats-lab), measures those failures.

Start with [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) (executed) or [`blog.md`](blog.md).

**fitcheck checks the promise for your data:**

1. **Fit:** it tries several distribution shapes (exponential, gamma, Weibull, lognormal; normal or t;
   Poisson or negative binomial; Bernoulli) using *maximum likelihood*, the standard way to fit, and
   ranks them by AIC (a fit score that penalises extra parameters). Because the best of a bad bunch can still be
   bad, it then tests whether the winner really fits and draws a QQ plot and a PIT histogram (pictures where a good
   fit looks like a straight line and a flat bar chart).
2. **Interval:** it computes several 95% intervals for the average: the classic t interval, a bootstrap
   (resampling) interval, a *profile-likelihood* interval built from the fitted model, and for percentages the Wald,
   Wilson and Clopper-Pearson intervals.
3. **Dependence check:** if the rows are in time order, it tests whether neighbouring values move together.
   If so, each value carries less new information than it seems to, and intervals must be wider.
4. **Self-check:** it invents hundreds of datasets like yours from every distribution that fits about as well
   as the best one, where the right answer is known, and counts how often each interval catches it. An
   interval is judged by its worst result, since we can't be sure which shape is the true one.
5. **Recommend:** it picks the narrowest interval that kept its promise, or says plainly that none did.

## Example: how long between big earthquakes?

Gaps between the 920 magnitude-6.5+ earthquakes of 2005-2024 (USGS catalog): the average gap is 7.9 days.
The best fit is a **gamma** distribution, far ahead of the exponential that "completely random arrivals"
would produce, because aftershocks cluster.

The clustering also means **neighbouring gaps are correlated**: a short gap tends to follow a short gap. The 919
gaps carry at most the information of 614 independent ones. When fitcheck simulates data with the same pattern of
correlation, the usual intervals catch the true average only 87% of the time. A block-bootstrap interval (it resamples
runs of neighbouring gaps) catches it 93.6% of the time, so the honest answer is **7.2 to 8.7 days**, about 25% wider. The full
report is [`reports/earthquake_gaps.md`](reports/earthquake_gaps.md).

On a small, skewed sample (100 values) the picture changes. The classic t interval catches the true
average only 82% of the time and the bootstrap 87%. The profile-likelihood interval, which uses the fitted
shape, catches it 95.5% of the time, so it is the one recommended.

## Example: is the Texas grid operator's demand forecast biased?

ERCOT publishes a day-ahead forecast of electricity demand, and EIA-930 records it next to actual demand
every hour. For 2024, summed by day:

- **Average error: the forecast runs 0.45% high.** Days in a row share weather, so their errors are correlated:
  365 days carry at most the information of 144 independent ones. Simulated with that pattern of correlation, the
  standard t interval catches the true average only 79% of the time. The block-bootstrap interval holds 94.6% and says
  **+0.12% to +0.77%**: a small but real over-forecast, with honest error bars about 50% wider than the naive ones.
- **Hours per day the forecast misses by more than 5%: 1.7 on average, in bursts.** A Poisson model (rare,
  independent misses) fits terribly: its "exact" interval catches the truth 23% of the time. The misses also have
  *long memory*: bad stretches last weeks, not days. Even intervals built for correlated data top out at 89%, so
  fitcheck says plainly that **no interval keeps its promise here**. The closest, 0.7 to 2.7 hours a day, comes with
  a warning. The report also notes the level may have drifted (2.4 a day in the first half of 2024, 1.1 in the second),
  which a test can't separate from a long random swing in one year of such persistent data.

Reports: [`reports/energy_erco_2024_error_pct.md`](reports/energy_erco_2024_error_pct.md),
[`reports/energy_erco_2024_miss_hours.md`](reports/energy_erco_2024_miss_hours.md).
Run `PYTHONPATH=src python demos/energy.py [--ba CISO] [--year 2023]` for any balancing authority and year.

## Use

```bash
pip install -e .
fitcheck data.csv --column wait_minutes --out reports/wait.md
```

## Web app (local)

```bash
pip install -r requirements-app.txt
PYTHONPATH=src python app/app.py      # then open http://127.0.0.1:8050
```

Upload a CSV (or pick one of three built-in examples), choose a column, and press Run. The page shows the
recommended interval, a chart of how often each interval caught the truth in the simulations (with the 95% promise
and the 93.5% pass mark marked), the fit pictures, and the full report.

## Limits

- The self-check assumes one of the well-fitting shapes is right. When values are in time order it checks for
  correlation between neighbours and, if found, simulates the data's own autocorrelation pattern up to about n/10
  lags (so weekly echoes and slow decay are included). It also tests whether the level drifts over time and says so,
  because with a drift there is no single "true average", only the average over your window. Cycles longer than about
  a tenth of the series are not modelled. Use `--unordered` when row order means nothing.
- It covers sampling noise only. It can't tell you if the data were collected badly.
