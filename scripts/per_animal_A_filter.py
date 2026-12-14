"""Fit recipient filters using infection rates inferred from paired donors.

Use the pair assignments in SupFig_1B and test the association between
donor growth rate and recipient contraction (Sections S7.6 and S11.3).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

from src.inference.D_estimation import solve_D, growth_only_survival
from scripts.sim_check_A_recovery import (
    A_from_lambda, LAMBDA_CRIT, C_FIX, TL_FIX, B_FIX,
)

DATA = Path("data/pbio.3003352.s007.xlsx")
MEDIAN_A = 1.6964   # the pooled value used in the manuscript


def build_pairs():
    """One row per donor-recipient pair, with the donor's lambda and A."""
    m = pd.read_excel(DATA, sheet_name="SupFig_1B")

    roles = (m[["experiment", "pair", "animal.number", "type", "cage"]]
             .drop_duplicates()
             .pivot_table(index=["experiment", "pair", "cage"],
                          columns="type", values="animal.number",
                          aggfunc="first")
             .reset_index()
             .rename(columns={"Inoculated": "donor", "Exposed": "recipient"}))

    titer = m.set_index(["animal.number", "dpi"])["titer"]

    rows = []
    for _, r in roles.iterrows():
        d = int(r.donor)
        try:
            lam = np.log(10) * (titer[(d, 2)] - titer[(d, 1)])
        except KeyError:
            lam = np.nan
        A = (A_from_lambda(lam)
             if np.isfinite(lam) and lam < LAMBDA_CRIT else np.nan)
        rows.append({
            "experiment": int(r.experiment), "pair": int(r.pair),
            "route": r.cage, "donor": d, "recipient": int(r.recipient),
            "lambda_donor": lam, "A_donor": A,
        })
    return pd.DataFrame(rows)


def run():
    pairs = build_pairs()
    rec = pd.read_csv("results/recipient_L1_L2.csv")
    df = rec.merge(pairs, left_on=["experiment", "gp"],
                   right_on=["experiment", "recipient"], how="left")

    print("=" * 100)
    print("per-recipient infection rate, taken from its own donor")
    print("=" * 100)
    print(f"{'exp':>3} {'pair':>4} {'route':>8} {'donor':>5} {'recip':>5} "
          f"{'lambda':>7} {'A_own':>7} {'p_obs':>8} "
          f"{'base_own':>8} {'D_own':>9} {'D_median':>9} "
          f"{'cat_own':>12} {'cat_median':>12}")

    out = []
    for _, r in df.iterrows():
        if r.p_obs > 5.0:          # GP14 expansion outlier
            continue

        A_own = r.A_donor
        has_own = np.isfinite(A_own)

        if has_own:
            base_own = growth_only_survival(r.delta_t, A_own, C_FIX, TL_FIX, B_FIX)
            D_own, needs_own, _ = solve_D(p_obs=r.p_obs, delta_t=r.delta_t,
                                          A=A_own, C=C_FIX, TL=TL_FIX, B=B_FIX)
        else:
            base_own, D_own, needs_own = np.nan, np.nan, None

        D_med, needs_med, base_med = solve_D(
            p_obs=r.p_obs, delta_t=r.delta_t,
            A=MEDIAN_A, C=C_FIX, TL=TL_FIX, B=B_FIX)

        def cat(p, needs):
            if needs is None:
                return "no A"
            if p >= 1.0:
                return "none"
            return "filter" if needs else "growth"

        row = {
            "experiment": int(r.experiment), "pair": int(r.pair),
            "route": r.route, "donor": int(r.donor), "recipient": int(r.gp),
            "lambda_donor": r.lambda_donor, "A_own": A_own,
            "p_obs": r.p_obs, "baseline_own": base_own,
            "D_own": D_own, "D_median": D_med,
            "cat_own": cat(r.p_obs, needs_own),
            "cat_median": cat(r.p_obs, needs_med),
        }
        out.append(row)

        fm = lambda v, w, p: (f"{v:>{w}.{p}f}" if np.isfinite(v) else f"{'--':>{w}}")
        print(f"{row['experiment']:>3} {row['pair']:>4} {row['route']:>8} "
              f"{row['donor']:>5} {row['recipient']:>5} "
              f"{fm(r.lambda_donor,7,3)} {fm(A_own,7,3)} {r.p_obs:>8.4f} "
              f"{fm(base_own,8,4)} {fm(D_own,9,5)} {D_med:>9.5f} "
              f"{row['cat_own']:>12} {row['cat_median']:>12}")

    res = pd.DataFrame(out)
    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/per_animal_A_filter.csv", index=False)

    print()
    print("=" * 100)
    print("classification: own A versus pooled median A")
    print("=" * 100)
    print(pd.crosstab(res.cat_own, res.cat_median,
                      rownames=["own A"], colnames=["median A"]).to_string())

    moved = res[(res.cat_own != res.cat_median) & (res.cat_own != "no A")]
    print()
    print(f"animals that change classification: {len(moved)}")
    if len(moved):
        print(moved[["experiment", "recipient", "p_obs", "A_own",
                     "cat_median", "cat_own"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    f = res[res.cat_own == "filter"]
    print()
    print(f"filter-needed with own A: n = {len(f)}, "
          f"median D = {f.D_own.median():.5f} "
          f"(Q1-Q3 {f.D_own.quantile(.25):.5f}-{f.D_own.quantile(.75):.5f})")
    fm_ = res[res.cat_median == "filter"]
    print(f"filter-needed with median A: n = {len(fm_)}, "
          f"median D = {fm_.D_median.median():.5f} "
          f"(Q1-Q3 {fm_.D_median.quantile(.25):.5f}-{fm_.D_median.quantile(.75):.5f})")

    # the Section 5 claim, tested directly
    print()
    print("=" * 100)
    print("does a donor's growth rate predict its own recipient's contraction?")
    print("=" * 100)
    t = res.dropna(subset=["lambda_donor", "p_obs"])
    for xcol in ["lambda_donor", "A_own"]:
        s = t.dropna(subset=[xcol])
        r_p, p_p = stats.pearsonr(s[xcol], np.log(s.p_obs))
        r_s, p_s = stats.spearmanr(s[xcol], s.p_obs)
        print(f"  {xcol:>13} vs log(p_obs):  Pearson r = {r_p:+.3f} (p = {p_p:.3f})"
              f"   Spearman rho = {r_s:+.3f} (p = {p_s:.3f})   n = {len(s)}")

    print()
    print("  by route:")
    for route, g in t.groupby("route"):
        print(f"    {route:>8}: n = {len(g):2d}, median p_obs = {g.p_obs.median():.4f}, "
              f"median donor lambda = {g.lambda_donor.median():.3f}")
    print()
    print("  by experiment:")
    for exp, g in t.groupby("experiment"):
        print(f"    E{exp}: n = {len(g):2d}, median p_obs = {g.p_obs.median():.4f}, "
              f"median donor lambda = {g.lambda_donor.median():.3f}")

    print()
    print("wrote results/per_animal_A_filter.csv")


if __name__ == "__main__":
    run()
