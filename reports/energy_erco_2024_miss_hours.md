# fitcheck report: ERCO 2024: hours per day with a forecast miss over 5%

365 values, treated as **count** data. Sample mean 1.734.

## Which distribution fits best (maximum likelihood, lower AIC is better)

| family | AIC | difference from best |
|---|---|---|
| negative_binomial | 1082.0 | 0.0 |
| poisson | 2258.7 | 1176.7 |

**Does the best one actually fit?** Kolmogorov-Smirnov distance 0.047, p = 0.17 (parametric bootstrap, 200 refits). No evidence of a poor fit. With dependent values this p-value is optimistic.

![QQ plot and PIT histogram](energy_erco_2024_miss_hours.png)

## Are the values independent?

**No.** Neighbouring values are correlated (lag-1 autocorrelation 0.49, Ljung-Box p = 3.1e-31). The 365 values carry roughly the information of 125 independent ones (judging by neighbours alone; slower patterns can lower this further). The self-check below simulates data with the same autocorrelation pattern, and four dependence-aware intervals are added.

## Is the level stable?

**Possibly not.** The first half averages 2.388 and the second half 1.077. The trend test (p = 0.067, allowing for correlation) is not conclusive: with this much persistence a real drift and a long random swing look alike. If a drift is plausible for this process, read the intervals below as the average over this window only.

## Does each 95% interval keep its promise for data like this?

Simulated 1000 datasets of size 365 from each plausible model (negative_binomial; AIC within 10 of the best), where the true mean is known, and counted how often each interval caught it. An interval is graded by its *worst* coverage, because we don't know which plausible model is true. The ± is the simulation's own noise (one standard error); an interval passes if its coverage is at least 93.5%.

| interval | on your data | coverage if negative_binomial | typical width |
|---|---|---|---|
| t | 1.343 to 2.126 | 60.3% ± 1.5% | 0.87 |
| bootstrap_bca | 1.386 to 2.158 | 59.7% ± 1.6% | 0.8811 |
| poisson_exact | 1.602 to 1.875 | 23.2% ± 1.3% | 0.2696 |
| profile_likelihood_negative_binomial | 1.34 to 2.289 | 60.8% ± 1.5% | 0.9147 |
| block_bootstrap | 0.9714 to 2.497 | 85.7% ± 1.1% | 1.62 |
| batch_means | 0.7375 to 2.731 | 88.9% ± 1.0% | 1.946 |
| t_newey_west | 0.8798 to 2.589 | 85.1% ± 1.1% | 1.614 |
| t_ar1_adjusted | 1.071 to 2.398 | 80.9% ± 1.2% | 1.397 |

**Recommended:** `batch_means`, 0.7375 to 2.731: **no interval kept its promise**; this is the closest. Treat it with caution.

_Caveat: the self-check assumes one of the plausible families is right and that the data's autocorrelation pattern up to about n/10 lags describes the dependence (cycles longer than that are not modelled; trends are tested above but not simulated). It measures sampling noise only, not data-collection or modelling choices._