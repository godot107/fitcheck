# fitcheck report: days between M6.5+ earthquakes, 2005-2024

919 values, treated as **positive** data. Sample mean 7.944.

## Which distribution fits best (maximum likelihood, lower AIC is better)

| family | AIC | difference from best |
|---|---|---|
| gamma | 5468.9 | 0.0 |
| weibull | 5501.6 | 32.7 |
| exponential | 5649.0 | 180.1 |
| lognormal | 5836.0 | 367.1 |

## Does each 95% interval keep its promise for data like this?

Simulated 200 datasets of size 919 from each plausible model (gamma; AIC within 10 of the best), where the true mean is known, and counted how often each interval caught it. An interval is graded by its *worst* coverage, because we don't know which plausible model is true.

| interval | on your data | coverage if gamma | typical width |
|---|---|---|---|
| t | 7.341 to 8.547 | 96.0% | 1.302 |
| bootstrap_bca | 7.366 to 8.599 | 95.5% | 1.303 |
| profile_likelihood_gamma | 7.321 to 8.639 | 95.5% | 1.316 |

**Recommended:** `t`, 7.341 to 8.547: the narrowest interval that kept its 95% promise.

_Caveat: the self-check assumes one of the plausible families is right and that the values are independent. It measures sampling noise only, not data-collection or modelling choices._