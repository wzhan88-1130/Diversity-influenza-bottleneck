"""Assess predictors of recipient diversity contraction (Section S7.6).

Regress log L2 on log L1 to avoid putting L1 on both sides of the model.
A slope of one corresponds to proportional retention of effective diversity.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats


def ols(X, y, names):
    """Least squares with standard errors, t statistics and 95% intervals."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    dof = n - k
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * XtX_inv))
    tstat = beta / se
    pval = 2 * stats.t.sf(np.abs(tstat), dof)
    crit = stats.t.ppf(0.975, dof)
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    out = pd.DataFrame({
        "term": names, "coef": beta, "se": se, "t": tstat, "p": pval,
        "lo95": beta - crit * se, "hi95": beta + crit * se,
    })
    return out, r2, dof


def run():
    rec = pd.read_csv("results/recipient_L1_L2.csv")
    pa = pd.read_csv("results/per_animal_A_filter.csv")
    d = (rec[rec.p_obs < 5.0]
         .merge(pa[["recipient", "route", "lambda_donor", "cat_median"]],
                left_on="gp", right_on="recipient", how="left"))

    d["logL1"] = np.log(d.L1)
    d["logL2"] = np.log(d.L2)
    d["logp"] = np.log(d.p_obs)
    d["direct"] = (d.route == "Direct").astype(float)
    d["E2"] = (d.experiment == 2).astype(float)
    d["E3"] = (d.experiment == 3).astype(float)
    d["needs"] = (d.cat_median == "filter").astype(float)

    print(f"n = {len(d)} recipients (GP14 excluded)\n")

    print("=" * 78)
    print("1. descriptives")
    print("=" * 78)
    print(d.groupby("experiment").agg(
        n=("gp", "size"), L1_median=("L1", "median"),
        p_obs_median=("p_obs", "median"), filter_needed=("needs", "sum")
    ).to_string())
    print()
    print(d.groupby("route").agg(
        n=("gp", "size"), L1_median=("L1", "median"),
        p_obs_median=("p_obs", "median"), filter_needed=("needs", "sum")
    ).to_string())

    print()
    print("=" * 78)
    print("2. is founding diversity confounded with experiment?")
    print("=" * 78)
    grand = d.logL1.mean()
    ss_tot = ((d.logL1 - grand) ** 2).sum()
    ss_between = sum(len(g) * (g.logL1.mean() - grand) ** 2
                     for _, g in d.groupby("experiment"))
    print(f"  variance in log L1 explained by experiment alone: "
          f"{100 * ss_between / ss_tot:.1f}%")
    f, p = stats.f_oneway(*[g.logL1.values for _, g in d.groupby("experiment")])
    print(f"  one-way ANOVA: F = {f:.1f}, p = {p:.2g}")
    print("  (if this is high, dose and batch cannot be separated by design)")

    print()
    print("=" * 78)
    print("3. does surviving diversity scale with founding diversity?")
    print("   slope of 1 means proportional, below 1 means density dependent")
    print("=" * 78)
    X = np.column_stack([np.ones(len(d)), d.logL1])
    res, r2, dof = ols(X, d.logL2.values, ["intercept", "log L1"])
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    b = res.loc[res.term == "log L1"].iloc[0]
    t1 = (b.coef - 1.0) / b.se
    print(f"\n  R^2 = {r2:.3f}")
    print(f"  test slope = 1:  t = {t1:.2f}, "
          f"p = {2*stats.t.sf(abs(t1), dof):.3f}")
    print(f"  is 1 inside the 95% interval? "
          f"{'yes' if b.lo95 <= 1 <= b.hi95 else 'NO'}")

    print()
    print("=" * 78)
    print("4. contraction against route and experiment")
    print("=" * 78)
    X = np.column_stack([np.ones(len(d)), d.direct, d.E2, d.E3])
    res, r2, dof = ols(X, d.logp.values,
                       ["intercept", "Direct vs Aerosol", "E2 vs E1", "E3 vs E1"])
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n  R^2 = {r2:.3f}   (on log contraction ratio)")

    print()
    print("=" * 78)
    print("5. power")
    print("=" * 78)
    print(f"  n = {len(d)}, with {int(d.direct.sum())} direct and "
          f"{int((1-d.direct).sum())} aerosol")
    for k, label in [(2, "simple regression"), (4, "route plus experiment")]:
        f2 = stats.f.ppf(0.80, k - 1, len(d) - k) * (k - 1) / (len(d) - k)
        print(f"  {label}: smallest R^2 detectable at 80% power is roughly "
              f"{f2/(1+f2):.2f}")

    Path("results").mkdir(exist_ok=True)
    d.to_csv("results/filter_covariates.csv", index=False)
    print("\nwrote results/filter_covariates.csv")


if __name__ == "__main__":
    run()
