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

**No.** Neighbouring values are correlated (lag-1 autocorrelation 0.20, Ljung-Box p = 7.4e-10). The 919 values carry roughly the information of 614 independent ones. The self-check below simulates data with the same dependence, and two dependence-aware intervals are added.

## Does each 95% interval keep its promise for data like this?

Simulated 200 datasets of size 919 from each plausible model (gamma; AIC within 10 of the best), where the true mean is known, and counted how often each interval caught it. An interval is graded by its *worst* coverage, because we don't know which plausible model is true.

| interval | on your data | coverage if gamma | typical width |
|---|---|---|---|
| t | 7.341 to 8.547 | 94.5% | 1.31 |
| bootstrap_bca | 7.34 to 8.572 | 93.5% | 1.301 |
| profile_likelihood_gamma | 7.321 to 8.639 | 93.5% | 1.318 |
| block_bootstrap | 7.274 to 8.626 | 96.0% | 1.481 |
| t_ar1_adjusted | 7.249 to 8.638 | 96.0% | 1.53 |

**Recommended:** `bootstrap_bca`, 7.34 to 8.572: the narrowest interval that kept its 95% promise.

_Caveat: the self-check assumes one of the plausible families is right and that the dependence between neighbouring values is roughly first-order (AR(1)-like). It measures sampling noise only, not data-collection or modelling choices._