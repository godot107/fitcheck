"""Plain-language markdown report from analyze()'s output."""


def to_markdown(r, label="your data"):
    rec = r["recommended"]
    lines = [f"# fitcheck report: {label}", "",
             f"{r['n']} values, treated as **{r['kind']}** data. Sample mean {r['sample_mean']:.4g}.", "",
             "## Which distribution fits best (maximum likelihood, lower AIC is better)", "",
             "| family | AIC | difference from best |", "|---|---|---|"]
    lines += [f"| {f['family']} | {f['aic']:.1f} | {f['delta_aic']:.1f} |" for f in r["fits"]]
    lines += ["", "## Does each 95% interval keep its promise for data like this?", "",
              f"Simulated {r['self_check']['sims']} datasets of size {r['n']} from the fitted "
              f"{r['self_check']['assumed_model']} model, where the true mean is known.", "",
              "| interval | on your data | coverage in self-check | typical width |", "|---|---|---|---|"]
    for name, res in r["self_check"]["results"].items():
        lo, hi = r["intervals_on_your_data"][name]
        w = res["median_width"]
        lines.append(f"| {name} | {lo:.4g} to {hi:.4g} | {res['coverage']:.1%} | {w:.4g} |" if w is not None
                     else f"| {name} | {lo:.4g} to {hi:.4g} | failed | - |")
    lo, hi = rec["range"]
    verdict = ("the narrowest interval that kept its 95% promise" if rec["keeps_promise"]
               else "**no interval kept its promise**; this is the closest. Treat it with caution")
    lines += ["", f"**Recommended:** `{rec['interval']}`, {lo:.4g} to {hi:.4g}: {verdict}.", "",
              "_Caveat: the self-check assumes the best-fitting family is right and that the values are "
              "independent. It measures sampling noise only, not data-collection or modelling choices._"]
    return "\n".join(lines)
