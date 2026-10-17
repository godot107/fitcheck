# fitcheck report: ERCO 2024: daily demand-forecast error, % of actual

365 values, treated as **real** data. Sample mean 0.4487.

## Which distribution fits best (maximum likelihood, lower AIC is better)

| family | AIC | difference from best |
|---|---|---|
| student_t | 1491.3 | 0.0 |
| normal | 1586.6 | 95.2 |

**Does the best one actually fit?** Kolmogorov-Smirnov distance 0.027, p = 0.44 (parametric bootstrap, 200 refits). No evidence of a poor fit. With dependent values this p-value is optimistic.

![QQ plot and PIT histogram](energy_erco_2024_error_pct.png)

## Are the values independent?

**No.** Neighbouring values are correlated (lag-1 autocorrelation 0.44, Ljung-Box p = 1.3e-13). The 365 values carry roughly the information of 144 independent ones (judging by neighbours alone; slower patterns can lower this further). The self-check below simulates data with the same autocorrelation pattern, and four dependence-aware intervals are added.

## Is the level stable?

No clear drift (first half 0.4611, second half 0.4363; trend test p = 0.42).

## Does each 95% interval keep its promise for data like this?

Simulated 1000 datasets of size 365 from each plausible model (student_t; AIC within 10 of the best), where the true mean is known, and counted how often each interval caught it. An interval is graded by its *worst* coverage, because we don't know which plausible model is true. The ± is the simulation's own noise (one standard error); an interval passes if its coverage is at least 93.5%.

| interval | on your data | coverage if student_t | typical width |
|---|---|---|---|
| t | 0.2307 to 0.6667 | 79.2% ± 1.3% | 0.4118 |
| bootstrap_bca | 0.2396 to 0.6502 | 78.8% ± 1.3% | 0.4084 |
| profile_likelihood_student_t | 0.1806 to 0.5227 | 81.4% ± 1.2% | 0.339 |
| block_bootstrap | 0.1244 to 0.773 | 94.6% ± 0.7% | 0.6222 |
| batch_means | 0.08343 to 0.814 | 95.0% ± 0.7% | 0.6839 |
| t_newey_west | 0.1667 to 0.7308 | 91.8% ± 0.9% | 0.5808 |
| t_ar1_adjusted | 0.1108 to 0.7866 | 96.2% ± 0.6% | 0.6354 |

**Recommended:** `block_bootstrap`, 0.1244 to 0.773: the narrowest interval that kept its 95% promise.

_Caveat: the self-check assumes one of the plausible families is right and that the data's autocorrelation pattern up to about n/10 lags describes the dependence (cycles longer than that are not modelled; trends are tested above but not simulated). It measures sampling noise only, not data-collection or modelling choices._