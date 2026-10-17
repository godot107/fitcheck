# fitcheck report: days between M6.5+ earthquakes, 2005-2024

919 values, treated as **positive** data. Sample mean 7.944.

## Which distribution fits best (maximum likelihood, lower AIC is better)

| family | AIC | difference from best |
|---|---|---|
| gamma | 5468.9 | 0.0 |
| weibull | 5501.6 | 32.7 |
| exponential | 5649.0 | 180.1 |
| lognormal | 5836.0 | 367.1 |

**Does the best one actually fit?** Kolmogorov-Smirnov distance 0.039, p = 0.025 (parametric bootstrap, 200 refits). No evidence of a poor fit. With dependent values this p-value is optimistic.

![QQ plot and PIT histogram](earthquake_gaps.png)

## Are the values independent?

**No.** Neighbouring values are correlated (lag-1 autocorrelation 0.20, Ljung-Box p = 7.4e-10). The 919 values carry roughly the information of 614 independent ones (judging by neighbours alone; slower patterns can lower this further). The self-check below simulates data with the same autocorrelation pattern, and four dependence-aware intervals are added.

## Is the level stable?

**Possibly not.** The first half averages 7.345 and the second half 8.543. The trend test (p = 0.081, allowing for correlation) is not conclusive: with this much persistence a real drift and a long random swing look alike. If a drift is plausible for this process, read the intervals below as the average over this window only.

## Does each 95% interval keep its promise for data like this?

Simulated 1000 datasets of size 919 from each plausible model (gamma; AIC within 10 of the best), where the true mean is known, and counted how often each interval caught it. An interval is graded by its *worst* coverage, because we don't know which plausible model is true. The ± is the simulation's own noise (one standard error); an interval passes if its coverage is at least 93.5%.

| interval | on your data | coverage if gamma | typical width |
|---|---|---|---|
| t | 7.341 to 8.547 | 86.6% ± 1.1% | 1.307 |
| bootstrap_bca | 7.34 to 8.572 | 86.9% ± 1.1% | 1.298 |
| profile_likelihood_gamma | 7.321 to 8.639 | 87.2% ± 1.1% | 1.313 |
| block_bootstrap | 7.223 to 8.664 | 93.6% ± 0.8% | 1.642 |
| batch_means | 7.025 to 8.863 | 94.1% ± 0.7% | 1.92 |
| t_newey_west | 7.221 to 8.667 | 93.7% ± 0.8% | 1.644 |
| t_ar1_adjusted | 7.249 to 8.638 | 92.8% ± 0.8% | 1.529 |

**Recommended:** `block_bootstrap`, 7.223 to 8.664: the narrowest interval that kept its 95% promise.

_Caveat: the self-check assumes one of the plausible families is right and that the data's autocorrelation pattern up to about n/10 lags describes the dependence (cycles longer than that are not modelled; trends are tested above but not simulated). It measures sampling noise only, not data-collection or modelling choices._