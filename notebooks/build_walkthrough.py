"""Build notebooks/walkthrough.ipynb: a markdown explanation before each short code cell.

Live examples use simulated data; the real-data sections read the reports the demos wrote to reports/
(run demos/earthquakes.py and demos/energy.py first).

  PYTHONPATH=src python notebooks/build_walkthrough.py
  PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# fitcheck walkthrough: error bars you can check

A 95% confidence interval promises to catch the true value 95% of the time. Whether it does depends on the
data. fitcheck checks the promise for *your* data in five steps:

1. **Fit:** try several distribution shapes by maximum likelihood and rank them by AIC.
2. **Does it fit?** Test the winner and draw QQ/PIT pictures.
3. **Independent?** If rows are in time order, test whether neighbours move together.
4. **Self-check:** simulate many datasets like yours, where the truth is known, and count how often each interval catches it.
5. **Recommend:** the narrowest interval that kept its promise, or a plain warning that none did."""),
    code("""import json
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from fitcheck import analyze
from fitcheck.report import to_markdown

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
rng = np.random.default_rng(0)

def coverage_table(r):
    return pd.DataFrame({k: {"coverage": v["coverage"], "± (simulation noise)": v["mc_se"], "typical width": v["median_width"]}
                         for k, v in r["self_check"]["results"].items()}).T.round(3)"""),

    md("""## 1. Small, skewed data: the classic interval quietly fails

100 values from a very skewed (lognormal) distribution, like incomes or insurance claims. The usual t interval
assumes the average is roughly bell-shaped, which takes far more than 100 values here."""),
    code("""x = rng.lognormal(0, 1.5, 100)
r = analyze(x, seed=0)
pd.DataFrame(r["fits"]).drop(columns="params").round(1)"""),
    md("""The self-check simulates 1,000 datasets from each well-fitting shape and grades each interval by its **worst**
coverage. The profile-likelihood interval uses the fitted shape (lesson 5 of stats-lab) and is the only one near 95%."""),
    code("coverage_table(r), r['recommended']"),

    md("""## 2. Rare events: the textbook percentage interval

1 conversion in 50 visitors. The Wald formula p̂ ± 1.96·√(p̂(1−p̂)/n) is in most textbooks. At rates this low it
catches the truth only about 60% of the time."""),
    code("""y = np.zeros(50, int); y[0] = 1
r = analyze(y, seed=1)
coverage_table(r), r['recommended']"""),
    md("""The likelihood-ratio (profile) interval matches Clopper-Pearson's coverage but is narrower, so it wins."""),

    md("""## 3. Correlated values: when 365 days are worth 144

When values are in time order and neighbours move together, each new value carries less new information.
Intervals that assume independence come out too narrow. Here is simulated data with the same fitted shape and a
lag-1 correlation of 0.6:"""),
    code("""from fitcheck import dependence
from fitcheck.families import fit_all
base = next(f for f in fit_all(rng.gamma(2, 3, 2000), "positive") if f.family == "gamma")
x = dependence.simulate_like(base, 200, 0.6, rng)
r = analyze(x, seed=2)
r["dependence"]"""),
    code("coverage_table(r), r['recommended']"),

    md("""## 4. Does the best shape actually fit?

AIC only ranks the candidates. Here every positive-valued shape is wrong (the data have two humps). The fit test
uses a *parametric bootstrap*: the textbook Kolmogorov-Smirnov p-value assumes known parameters and almost never
rejects once they're fitted."""),
    code("""x = np.concatenate([rng.normal(3, 0.3, 150), rng.normal(8, 0.5, 150)])
r = analyze(x, sims=20, seed=3, ordered=False, figure_path=ROOT / "reports" / "_walkthrough_bimodal.png")
r["best_family"], r["goodness_of_fit"]"""),
    code("Image(filename=str(ROOT / 'reports' / '_walkthrough_bimodal.png'))"),

    md("""## 5. Real data: gaps between big earthquakes (USGS, M6.5+, 2005-2024)

The gamma shape fits best: short gaps are too common for completely random arrivals, because aftershocks cluster.
The same clustering makes neighbouring gaps correlated, so the honest interval for the average gap is wider."""),
    code("""eq = json.loads((ROOT / "reports/earthquake_gaps.json").read_text())
display(Image(filename=str(ROOT / "reports/earthquake_gaps.png")))
eq["dependence"]["lag1_autocorrelation"], eq["dependence"]["effective_n_ar1"], coverage_table(eq), eq["recommended"]"""),

    md("""## 6. Real data: is the Texas grid forecast biased? (EIA-930, ERCOT 2024)

Daily demand-forecast error, in % of actual demand."""),
    code("""en = json.loads((ROOT / "reports/energy_erco_2024_error_pct.json").read_text())
display(Image(filename=str(ROOT / "reports/energy_erco_2024_error_pct.png")))
en["sample_mean"], en["dependence"]["effective_n_ar1"], coverage_table(en), en["recommended"]"""),
    md("""The forecast runs about 0.45% high, and the honest interval (+0.12% to +0.77%) still excludes zero. Hours per day
with a miss over 5% are a count, far more bursty than a Poisson model allows, and with long memory: no interval
keeps its promise, and the report says so."""),
    code("""mh = json.loads((ROOT / "reports/energy_erco_2024_miss_hours.json").read_text())
pd.DataFrame(mh["fits"]).drop(columns="params").round(1), coverage_table(mh), mh["recommended"]"""),

    md("""## The full report

Every run produces a plain-language markdown report like this one (from the energy demo):"""),
    code("display(Markdown((ROOT / 'reports/energy_erco_2024_error_pct.md').read_text().replace('](', '](../reports/')))"),

    md("""## Takeaways

- An interval's "95%" depends on your data. Check it by simulation instead of assuming it.
- Small skewed samples, rare events and correlated values are where the textbook intervals fail, by 10-60 points.
- Use the fitted shape (profile likelihood) when the shape fits, and dependence-aware intervals when values cluster.
- Every check here covers sampling noise only. Data collection and model choices still need human judgement."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).with_name("walkthrough.ipynb"))
