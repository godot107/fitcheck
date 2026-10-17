"""Plain-language markdown report from analyze()'s output."""
from pathlib import Path


def to_markdown(r, label="your data"):
    rec = r["recommended"]
    lines = [f"# fitcheck report: {label}", "",
             f"{r['n']} values, treated as **{r['kind']}** data. Sample mean {r['sample_mean']:.4g}.", "",
             "## Which distribution fits best (maximum likelihood, lower AIC is better)", "",
             "| family | AIC | difference from best |", "|---|---|---|"]
    lines += [f"| {f['family']} | {f['aic']:.1f} | {f['delta_aic']:.1f} |" for f in r["fits"]]
    g = r["goodness_of_fit"]
    if g.get("ks_distance") is not None:
        lines += ["", f"**Does the best one actually fit?** Kolmogorov-Smirnov distance {g['ks_distance']:.3f}, "
                  f"p = {g['p_value']:.2g} (parametric bootstrap, {g['n_boot']} refits). "
                  + ("**Poor fit: even the best family is clearly wrong**, so the model-based interval and the "
                     "self-check below are less trustworthy. Treat the t/bootstrap results with extra caution too."
                     if g["poor_fit"] else "No evidence of a poor fit.")
                  + (" With dependent values this p-value is optimistic." if r["dependence"]["dependent"] else "")]
    if r.get("figure"):
        lines += ["", f"![QQ plot and PIT histogram]({Path(r['figure']).name})"]
    dep = r["dependence"]
    lines += ["", "## Are the values independent?", ""]
    if not dep["tested"]:
        lines.append(f"Not tested ({dep['reason']}).")
    elif dep["dependent"]:
        lines.append(f"**No.** Neighbouring values are correlated (lag-1 autocorrelation {dep['lag1_autocorrelation']:.2f}, "
                     f"Ljung-Box p = {dep['p_value']:.2g}). The {r['n']} values carry roughly the information of "
                     f"{dep['effective_n_ar1']:.0f} independent ones (judging by neighbours alone; slower patterns can lower "
                     "this further). The self-check below simulates data with the same autocorrelation pattern, and four "
                     "dependence-aware intervals are added.")
    else:
        lines.append(f"No evidence of dependence between neighbouring values (lag-1 autocorrelation "
                     f"{dep['lag1_autocorrelation']:.2f}, Ljung-Box p = {dep['p_value']:.2g}).")
    tr = r.get("trend", {"tested": False})
    if tr["tested"]:
        lines += ["", "## Is the level stable?", ""]
        if tr["drifting"]:
            lines.append(f"**No.** The level drifts: the first half averages {tr['first_half_mean']:.4g}, the second half "
                         f"{tr['second_half_mean']:.4g} (trend test p = {tr['p_value']:.2g}, allowing for correlation). With a "
                         "drifting level there is no single true mean: any interval below describes only the average over "
                         "this particular window, and the self-check, which simulates a stable level, is optimistic. "
                         "Consider modelling the trend or analysing stable periods separately.")
        elif tr["p_value"] < 0.10:
            lines.append(f"**Possibly not.** The first half averages {tr['first_half_mean']:.4g} and the second half "
                         f"{tr['second_half_mean']:.4g}. The trend test (p = {tr['p_value']:.2g}, allowing for correlation) is not "
                         "conclusive: with this much persistence a real drift and a long random swing look alike. If a drift "
                         "is plausible for this process, read the intervals below as the average over this window only.")
        else:
            lines.append(f"No clear drift (first half {tr['first_half_mean']:.4g}, second half {tr['second_half_mean']:.4g}; "
                         f"trend test p = {tr['p_value']:.2g}).")
    sc = r["self_check"]
    models = sc["models"]
    lines += ["", "## Does each 95% interval keep its promise for data like this?", "",
              f"Simulated {sc['sims']} datasets of size {r['n']} from each plausible model "
              f"({', '.join(models)}; AIC within 10 of the best), where the true mean is known, and counted "
              "how often each interval caught it. An interval is graded by its *worst* coverage, because we "
              "don't know which plausible model is true. The ± is the simulation's own noise (one standard error); "
              "an interval passes if its coverage is at least 93.5%.", "",
              "| interval | on your data | " + " | ".join(f"coverage if {m}" for m in models) + " | typical width |",
              "|---|---|" + "---|" * len(models) + "---|"]
    for name, res in sc["results"].items():
        lo, hi = r["intervals_on_your_data"][name]
        covs = " | ".join(f"{sc['per_model'][m][name]['coverage']:.1%} ± {sc['per_model'][m][name]['mc_se']:.1%}"
                          for m in models)
        w = res["median_width"]
        lines.append(f"| {name} | {lo:.4g} to {hi:.4g} | {covs} | {w:.4g} |" if w is not None
                     else f"| {name} | {lo:.4g} to {hi:.4g} | {covs} | - |")
    lo, hi = rec["range"]
    verdict = ("the narrowest interval that kept its 95% promise" if rec["keeps_promise"]
               else "**no interval kept its promise**; this is the closest. Treat it with caution")
    if not rec.get("level_stable", True):
        verdict += ". **The level drifts**, so this is the average over this window only, not a stable mean"
    lines += ["", f"**Recommended:** `{rec['interval']}`, {lo:.4g} to {hi:.4g}: {verdict}.", "",
              "_Caveat: the self-check assumes one of the plausible families is right and that "
              + ("the data's autocorrelation pattern up to about n/10 lags describes the dependence (cycles longer "
                 "than that are not modelled; trends are tested above but not simulated). "
                 if r["dependence"]["dependent"] else "the values are independent. ")
              + "It measures sampling noise only, not data-collection or modelling choices._"]
    return "\n".join(lines)
