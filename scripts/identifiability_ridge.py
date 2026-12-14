"""Report the fitted-filter ranges over A for Section S11.3."""

import numpy as np
import pandas as pd
from pathlib import Path
from src.inference.D_estimation import solve_D, growth_only_survival
from scripts.sim_check_A_recovery import C_FIX, TL_FIX, B_FIX

# Donor-derived quartiles and an assumed interval motivated by assay error.
A_Q1, A_MED, A_Q3 = 1.1374, 1.6964, 2.4014      # across-animal quartiles
A_CI_LO, A_CI_HI = 0.81, 3.48                   # assumed sensitivity endpoints
A_GRID = np.geomspace(0.5, 10.0, 22)            # the stated finite grid
# Legacy variable and CSV column names containing CI or unconstrained are
# preserved for compatibility. They do not denote recipient confidence
# intervals or evaluation of every possible A.


def ridge_for(p_obs, delta_t, A_values):
    """D as a function of A along the locus reproducing p_obs."""
    out = []
    for A in A_values:
        base = growth_only_survival(delta_t, A, C_FIX, TL_FIX, B_FIX)
        if p_obs >= base:
            out.append(np.nan)          # not below the screening baseline
        else:
            D, _, _ = solve_D(p_obs=p_obs, delta_t=delta_t,
                              A=A, C=C_FIX, TL=TL_FIX, B=B_FIX)
            out.append(D)
    return np.array(out)


def span(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    return (v.min(), v.max(), v.max() / v.min()) if v.size else (np.nan,) * 3


def run():
    rec = pd.read_csv("results/recipient_L1_L2.csv")
    rec = rec[rec.p_obs < 5.0]

    # Recipients below the representation screening baseline at the median A.
    base_med = growth_only_survival(1.0, A_MED, C_FIX, TL_FIX, B_FIX)
    filt = rec[rec.p_obs < base_med].copy()
    print(f"Growth-only screening baseline at median A = {base_med:.4f}")
    print(f"Recipients below the screening baseline = {len(filt)}\n")

    rows = []
    for _, r in filt.iterrows():
        gp = int(r.gp)
        D_free = ridge_for(r.p_obs, r.delta_t, A_GRID)
        D_ci = ridge_for(r.p_obs, r.delta_t, np.array([A_CI_LO, A_CI_HI]))
        D_q = ridge_for(r.p_obs, r.delta_t, np.array([A_Q1, A_MED, A_Q3]))

        lo_f, hi_f, fac_f = span(D_free)
        lo_c, hi_c, fac_c = span(D_ci)

        # A NaN endpoint means that the observation is at or above the
        # representation screening baseline there. This does not establish
        # that growth alone reproduces the observed effective diversity.
        # The screening class, as well as the fitted D, then depends on A.
        robust = bool(np.all(np.isfinite(D_ci)))

        rows.append({
            "experiment": int(r.experiment), "gp": gp, "p_obs": r.p_obs,
            "D_at_Q1": D_q[0], "D_at_median": D_q[1], "D_at_Q3": D_q[2],
            "D_lo_titer_CI": lo_c, "D_hi_titer_CI": hi_c,
            "fold_titer_CI": fac_c if robust else np.nan,
            "filter_robust_over_A_CI": robust,
            "D_lo_unconstrained": lo_f, "D_hi_unconstrained": hi_f,
            "fold_unconstrained": fac_f,
        })

    df = pd.DataFrame(rows).sort_values(["experiment", "gp"])
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/identifiability_ridge.csv", index=False)

    print("=" * 104)
    print("D along the ridge at assumed endpoints and over the stated A grid")
    print("=" * 104)
    print(f"{'exp':>3} {'gp':>4} {'p_obs':>8} {'D(Q1)':>9} {'D(med)':>9} "
          f"{'D(Q3)':>9} | {'D range, endpoints':>22} {'fold':>6} | "
          f"{'D range, stated grid':>24} {'fold':>8}")
    for _, r in df.iterrows():
        print(f"{r.experiment:>3.0f} {r.gp:>4.0f} {r.p_obs:>8.4f} "
              f"{r.D_at_Q1:>9.5f} {r.D_at_median:>9.5f} {r.D_at_Q3:>9.5f} | "
              f"{r.D_lo_titer_CI:>10.5f} to {r.D_hi_titer_CI:<9.5f} "
              f"{r.fold_titer_CI:>6.1f} | "
              f"{r.D_lo_unconstrained:>10.6f} to {r.D_hi_unconstrained:<10.5f} "
              f"{r.fold_unconstrained:>8.1f}")

    print()
    print(f"Median fold-range in D at the assumed A interval endpoints = "
          f"{df.fold_titer_CI.median():.1f}")
    print(f"Median fold-range in D over the stated A grid from {A_GRID[0]:.1f}"
          f" to {A_GRID[-1]:.0f} = {df.fold_unconstrained.median():.1f}")
    print()
    nrob = int(df.filter_robust_over_A_CI.sum())
    print(f"The observed ratio is below the screening baseline at both assumed "
          f"A endpoints for {nrob} of {len(df)} animals")
    if nrob < len(df):
        weak = df[~df.filter_robust_over_A_CI]
        print("  Animals at or above the screening baseline at one or both "
              "assumed A endpoints")
        for _, r in weak.iterrows():
            print(f"    E{r.experiment:.0f} GP{r.gp:.0f}  p_obs = {r.p_obs:.4f}")
    print(f"  Largest fitted D at either assumed A endpoint, across animals = "
          f"{df.D_hi_titer_CI.max():.4f}")

    print("wrote results/identifiability_ridge.csv")


if __name__ == "__main__":
    run()
