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

Simulated 200 datasets of size 919 from the fitted gamma model, where the true mean is known.

| interval | on your data | coverage in self-check | typical width |
|---|---|---|---|
| t | 7.341 to 8.547 | 96.5% | 1.337 |
| bootstrap_bca | 7.366 to 8.599 | 95.5% | 1.329 |
| model_based | 7.376 to 8.598 | 95.5% | 1.298 |

**Recommended:** `model_based`, 7.376 to 8.598: the narrowest interval that kept its 95% promise.

_Caveat: the self-check assumes the best-fitting family is right and that the values are independent. It measures sampling noise only, not data-collection or modelling choices._