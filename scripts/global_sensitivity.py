"""Run the Latin hypercube analysis in Section S11.3.

Sample B, C, the eclipse period, the growth rate and the founder count.
Infer A from the characteristic equation and report partial rank correlations
for the fitted filter. Count infeasible growth-rate draws separately.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.optimize import brentq

from src.models.viral_growth import G_eq_all_steps

N_SAMPLES = 500
DT = 1.0
GRID = 300          # PGF points per step; 300 is ample for this purpose
LAMBDA_SD = 0.81    # per day, from Appendix C

RANGES = {
    "B":   (5.0, 20.0),
    "C":   (2.4, 7.2),
    "T_L": (0.21, 0.50),
    "m":   (1.0, 20.0),
}

FOCUS = [2, 26, 38, 46]     # recipients spanning the contraction range


def lhs(n, k, rng):
    """Latin hypercube sample on the unit cube."""
    cut = np.linspace(0, 1, n + 1)
    u = rng.random((n, k))
    pts = cut[:n, None] + u * (cut[1:, None] - cut[:n, None])
    for j in range(k):
        pts[:, j] = rng.permutation(pts[:, j])
    return pts


# The method-of-steps solver carries a factor exp(mu * T_L) with mu = A + C.
# Checked against direct simulation it is accurate to mu ~ 60 and has lost all
# accuracy by mu ~ 120, returning negative probabilities. Draws beyond the
# guard sit close to the stability boundary, where A diverges, and are reported
# separately rather than silently dropped.
MU_MAX = 60.0


def A_from(lam, B, C, TL):
    denom = B * np.exp(-lam * TL) - 1.0
    return (lam + C) / denom if denom > 0 else np.nan


def usable(lam, B, C, TL):
    A = A_from(lam, B, C, TL)
    return np.isfinite(A) and A > 0 and (A + C) <= MU_MAX


def G0(lam, B, C, TL):
    A = A_from(lam, B, C, TL)
    if not usable(lam, B, C, TL):
        return np.nan
    try:
        return float(G_eq_all_steps(x=0.0, t=DT, A=A, C=C, TL=TL, B=B,
                                    n_points_per_step=GRID))
    except Exception:
        return np.nan


def solve_D_m(p_obs, lam, B, C, TL, m):
    """Filter strength when each lineage is founded by m virions."""
    A = A_from(lam, B, C, TL)
    if not usable(lam, B, C, TL):
        return np.nan
    target = 1.0 - (1.0 - p_obs) ** (1.0 / m)      # required per-founder survival
    f = lambda D: (1.0 - float(G_eq_all_steps(x=1.0 - D, t=DT, A=A, C=C,
                                              TL=TL, B=B,
                                              n_points_per_step=GRID))) - target
    try:
        if f(1.0) < 0:
            return np.nan                           # no filter can be this weak
        return brentq(f, 1e-12, 1.0, xtol=1e-10)
    except Exception:
        return np.nan


def prcc(X, y, names):
    """Partial rank correlation of each column of X with y."""
    R = np.apply_along_axis(stats.rankdata, 0, X).astype(float)
    ry = stats.rankdata(y).astype(float)
    n, k = R.shape
    out = []
    for j in range(k):
        others = np.delete(R, j, axis=1)
        Z = np.column_stack([np.ones(n), others])
        bx, *_ = np.linalg.lstsq(Z, R[:, j], rcond=None)
        by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
        rx, ryr = R[:, j] - Z @ bx, ry - Z @ by
        r = np.corrcoef(rx, ryr)[0, 1]
        dof = n - 2 - (k - 1)
        t = r * np.sqrt(dof / max(1 - r**2, 1e-300))
        out.append({"parameter": names[j], "PRCC": r,
                    "p": 2 * stats.t.sf(abs(t), dof)})
    return pd.DataFrame(out)


def run():
    rng = np.random.default_rng(606)
    rec = pd.read_csv("results/recipient_L1_L2.csv").set_index("gp")
    pa = pd.read_csv("results/per_animal_A_filter.csv").set_index("recipient")

    names = ["B", "C", "T_L", "m", "lambda"]
    results = {}

    for gp in FOCUS:
        lam0 = pa.loc[gp, "lambda_donor"]
        p_obs = rec.loc[gp, "p_obs"]
        u = lhs(N_SAMPLES, 5, rng)

        B = RANGES["B"][0] + u[:, 0] * np.ptp(RANGES["B"])
        C = RANGES["C"][0] + u[:, 1] * np.ptp(RANGES["C"])
        TL = RANGES["T_L"][0] + u[:, 2] * np.ptp(RANGES["T_L"])
        m = np.round(RANGES["m"][0] + u[:, 3] * np.ptp(RANGES["m"]))
        lam = lam0 + stats.norm.ppf(np.clip(u[:, 4], 1e-6, 1 - 1e-6)) * LAMBDA_SD
        lam = np.clip(lam, 0.01, None)

        X = np.column_stack([B, C, TL, m, lam])
        D, needs, feasible = [], [], []
        n_unstable = n_nearcrit = 0
        for i in range(N_SAMPLES):
            lam_crit = np.log(B[i]) / TL[i]
            if lam[i] >= lam_crit:
                n_unstable += 1
                feasible.append(False); D.append(np.nan); needs.append(np.nan)
                continue
            if not usable(lam[i], B[i], C[i], TL[i]):
                n_nearcrit += 1
                feasible.append(False); D.append(np.nan); needs.append(np.nan)
                continue
            feasible.append(True)
            g = G0(lam[i], B[i], C[i], TL[i])
            base = 1.0 - g ** m[i] if np.isfinite(g) else np.nan
            nf = bool(p_obs < base) if np.isfinite(base) else False
            needs.append(nf)
            D.append(solve_D_m(p_obs, lam[i], B[i], C[i], TL[i], m[i])
                     if nf else 1.0)

        feasible = np.array(feasible)
        D = np.array(D, dtype=float)
        needs = np.array(needs, dtype=float)
        ok = feasible & np.isfinite(D)

        print("=" * 74)
        print(f"GP{gp}   p_obs = {p_obs:.4f}   lambda = {lam0:.3f} /day")
        print("=" * 74)
        print(f"  draws violating stability (lambda >= ln B / T_L): "
              f"{100*n_unstable/N_SAMPLES:.1f}%")
        print(f"  draws too close to that boundary to solve:        "
              f"{100*n_nearcrit/N_SAMPLES:.1f}%")
        print(f"  usable draws:                                     "
              f"{100*feasible.mean():.1f}%")
        print(f"  classified as needing a filter:       "
              f"{100*np.nanmean(needs[feasible]):.1f}% of feasible draws")
        d_f = D[ok & (D < 1)]
        if d_f.size:
            print(f"  D-hat across draws: median {np.median(d_f):.5f}, "
                  f"90% range {np.quantile(d_f,0.05):.5f} to "
                  f"{np.quantile(d_f,0.95):.5f} "
                  f"({np.quantile(d_f,0.95)/np.quantile(d_f,0.05):.0f}-fold)")

        sub = ok & (D < 1)
        if sub.sum() > 30:
            t1 = prcc(X[sub], np.log(D[sub]), names)
            print("\n  PRCC with log D-hat:")
            print(t1.to_string(index=False,
                               float_format=lambda v: f"{v:.3f}"))
        if feasible.sum() > 30 and 0 < np.nanmean(needs[feasible]) < 1:
            t2 = prcc(X[feasible], needs[feasible], names)
            print("\n  PRCC with needing a filter:")
            print(t2.to_string(index=False,
                               float_format=lambda v: f"{v:.3f}"))
            results[gp] = (t1 if sub.sum() > 30 else None, t2)
        print()

    Path("results").mkdir(exist_ok=True)
    rows = []
    for gp, (t1, t2) in results.items():
        if t1 is not None:
            for _, r in t1.iterrows():
                rows.append({"gp": gp, "output": "log D", **r.to_dict()})
        for _, r in t2.iterrows():
            rows.append({"gp": gp, "output": "needs filter", **r.to_dict()})
    pd.DataFrame(rows).to_csv("results/global_sensitivity.csv", index=False)
    print("wrote results/global_sensitivity.csv")


if __name__ == "__main__":
    run()
