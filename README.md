# fitcheck: error bars you can check

Most tools print a 95% confidence interval and move on. But "95%" is a promise: the method should
catch the true value 95% of the time. Whether it does depends on your data. For small, skewed or
rare-event data, the usual formulas can quietly deliver 65-85% instead. The companion lab,
[stats-lab](../stats-lab), measures those failures.

**fitcheck checks the promise for your data:**

1. **Fit:** it tries several distribution shapes (exponential, gamma, Weibull, lognormal; normal or t;
   Poisson or negative binomial; Bernoulli) using *maximum likelihood*, the standard way to fit, and
   ranks them by AIC (a fit score that penalises extra parameters).
2. **Interval:** it computes several 95% intervals for the average: the classic t interval, a bootstrap
   (resampling) interval, one built from the fitted model, and for percentages the Wald, Wilson and Clopper-Pearson intervals.
3. **Self-check:** it invents hundreds of datasets like yours from the fitted model, where the right answer
   is known, and counts how often each interval catches it.
4. **Recommend:** it picks the narrowest interval that kept its promise, or says plainly that none did.

## Example: how long between big earthquakes?

Gaps between the 920 magnitude-6.5+ earthquakes of 2005-2024 (USGS catalog): the average gap is 7.9 days.
The best fit is a **gamma** distribution, far ahead of the exponential that "completely random arrivals"
would produce, because aftershocks cluster. With 919 gaps every interval keeps its promise, and the
recommended one is **7.4 to 8.6 days**. The full report is [`reports/earthquake_gaps.md`](reports/earthquake_gaps.md).

On a small, skewed sample the same check shows no interval reaching 95%, and the report says so
rather than printing false precision.

## Use

```bash
pip install -e .
fitcheck data.csv --column wait_minutes --out reports/wait.md
```

## Limits

- The self-check assumes the best-fitting shape is right and the values are independent. Clustered data
  (like the earthquakes) break independence. A dependence check is on the TODO list.
- It covers sampling noise only. It can't tell you if the data were collected badly.
