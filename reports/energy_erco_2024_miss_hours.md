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

**No.** Neighbouring values are correlated (lag-1 autocorrelation 0.49, Ljung-Box p = 3.1e-31). The 365 values carry roughly the information of 125 independent ones. The self-check below simulates data with the same dependence, and two dependence-aware intervals are added.

## Does each 95% interval keep its promise for data like this?

Simulated 200 datasets of size 365 from each plausible model (negative_binomial; AIC within 10 of the best), where the true mean is known, and counted how often each interval caught it. An interval is graded by its *worst* coverage, because we don't know which plausible model is true.

| interval | on your data | coverage if negative_binomial | typical width |
|---|---|---|---|
| t | 1.343 to 2.126 | 79.5% | 0.9041 |
| bootstrap_bca | 1.38 to 2.135 | 80.5% | 0.9141 |
| poisson_exact | 1.602 to 1.875 | 32.5% | 0.2718 |
| profile_likelihood_negative_binomial | 1.34 to 2.289 | 83.5% | 0.9382 |
| block_bootstrap | 1.153 to 2.408 | 94.5% | 1.169 |
| t_ar1_adjusted | 1.071 to 2.398 | 95.0% | 1.256 |

**Recommended:** `block_bootstrap`, 1.153 to 2.408: the narrowest interval that kept its 95% promise.

_Caveat: the self-check assumes one of the plausible families is right and that the dependence between neighbouring values is roughly first-order (AR(1)-like). It measures sampling noise only, not data-collection or modelling choices._