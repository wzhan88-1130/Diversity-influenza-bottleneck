"""Spread of the fitted filtering parameter in the Latin hypercube analysis,
computed with a second solver (Supplementary Section S11.3).

scripts/global_sensitivity.py draws 500 Latin hypercube settings of B, C,
T_L, the growth rate, and the number of founding virions per lineage for
four recipients, and fits D at each setting. This script repeats that design
draw for draw, with the same seed, and solves the generating function with a
different scheme. The scheme uses the exact integrating factor on each time
step with the forcing taken linear in time, and it treats all settings at
once. Its results at 300 and at 1,200 steps per eclipse period agree, so they
are taken as converged.

The two solvers agree on the screening counts and on the order of the
partial rank correlations. For a typical draw their fitted D values differ by
2.5 percent or less. They differ by much more in the lower tail of the fitted
values, which the trapezoid rule in src/models/viral_growth.py resolves less
well at 300 points per eclipse period. The ratio of the 95th to the 5th
percentile of fitted D reported in the supplement is the one printed here.

Run from the archive root with

    python checks/global_sensitivity_fine_grid.py
    python checks/global_sensitivity_fine_grid.py --compare

The second form also repeats the calculation with the solver in src/ and
compares the two draw by draw. That takes several minutes.

Reads   results/recipient_L1_L2.csv and results/per_animal_A_filter.csv
Writes  results/global_sensitivity_fine_grid.csv
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import scripts.global_sensitivity as gs  # noqa: E402
from src.models.viral_growth import G_eq_all_steps  # noqa: E402

NAMES = ["B", "C", "T_L", "m", "lambda"]


def G_vec(x, A, C, TL, B, t_end=1.0, n=300):
    """G(x, t_end) for arrays of settings. Method of steps, exact integrating
    factor, forcing taken linear in time on each step of length TL / n."""
    A = np.asarray(A, float); C = np.asarray(C, float)
    TL = np.asarray(TL, float); B = np.asarray(B, float)
    S = A.size
    x = np.broadcast_to(np.asarray(x, float), (S,)).copy()
    mu = A + C
    h = TL / n
    e = np.exp(-mu * h)
    z = mu * h
    wb = (z - 1.0 + e) / (mu * z)
    wa = (1.0 - e) / mu - wb
    r = t_end / h
    j = np.floor(r).astype(int)
    frac = r - j
    K = int(j.max()) + 1
    hist = np.empty((n + 1, S))
    hist[0] = x
    G = x.copy()
    out = np.full(S, np.nan)
    F_one = C + A
    F_l = F_one.copy()
    for k in range(K):
        if k + 1 <= n:
            F_r = F_one
            if k == 0:
                F_l = F_one
        else:
            F_r = C + A * np.power(hist[(k + 1 - n) % (n + 1)], B)
        if k == n:
            F_l = C + A * np.power(hist[0], B)
        Gn = e * G + wa * F_l + wb * F_r
        hit = j == k
        if hit.any():
            out[hit] = G[hit] + frac[hit] * (Gn[hit] - G[hit])
        G = Gn
        hist[(k + 1) % (n + 1)] = G
        F_l = F_r
    return out


def solve_D_vec(target, A, C, TL, B, n=300, iters=60):
    """Bisection in log D for 1 - G(1 - D, 1) = target, all settings at once."""
    lo = np.full(A.size, np.log(1e-12))
    hi = np.zeros(A.size)
    s1 = 1.0 - G_vec(0.0, A, C, TL, B, n=n)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = 1.0 - G_vec(1.0 - np.exp(mid), A, C, TL, B, n=n)
        up = s < target
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    D = np.exp(0.5 * (lo + hi))
    D[s1 < target] = np.nan
    return D


def summarize(tag, X, D):
    """Print and return the summary of the settings with a fitted D below one."""
    sub = np.isfinite(D) & (D < 1)
    d = D[sub]
    table = gs.prcc(X[sub], np.log(d), NAMES).set_index("parameter")
    order = table["PRCC"].abs().sort_values(ascending=False)
    q05, q50, q95 = np.quantile(d, [0.05, 0.5, 0.95])
    line = "  ".join(f"{k}={table.loc[k, 'PRCC']:+.3f}" for k in order.index)
    print(f"  {tag:<24} n={sub.sum():3d}  median D={q50:.5f}  "
          f"fold={q95 / q05:6.1f}   PRCC: {line}")
    row = dict(fitted_draws=int(sub.sum()), D_q05=q05, D_median=q50, D_q95=q95,
               fold_range=q95 / q05)
    row.update({f"PRCC_{k}": float(table.loc[k, "PRCC"]) for k in NAMES})
    return sub, row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--compare", action="store_true",
                        help="also run the solver in src/ and compare draw by draw")
    args = parser.parse_args()

    print("== the two solvers at single settings ==")
    for (A, C, T, B, x) in [(1.6964, 4.8, 0.25, 10, 0.0), (1.6964, 4.8, 0.25, 10, 0.99),
                            (3.0, 6.0, 0.25, 17, 0.0), (0.7, 2.5, 0.25, 5, 0.3),
                            (3.0, 6.0, 0.40, 17, 0.0), (0.7, 2.5, 0.21, 5, 0.3),
                            (12.0, 7.0, 0.33, 20, 0.0)]:
        ref = float(G_eq_all_steps(x, 1.0, A, C, T, B, n_points_per_step=300))
        a = float(G_vec(x, [A], [C], [T], [B])[0])
        b = float(G_vec(x, [A], [C], [T], [B], n=3000)[0])
        print(f"  A={A:<6} C={C} TL={T} B={B:<2} x={x:<4}: src solver {ref:.6f}  "
              f"this solver n=300 {a:.6f}  n=3000 {b:.6f}")

    rng = np.random.default_rng(606)
    rec = pd.read_csv("results/recipient_L1_L2.csv").set_index("gp")
    pa = pd.read_csv("results/per_animal_A_filter.csv").set_index("recipient")
    N = gs.N_SAMPLES
    rows = []

    for gp in gs.FOCUS:
        lam0 = pa.loc[gp, "lambda_donor"]
        p_obs = rec.loc[gp, "p_obs"]
        u = gs.lhs(N, 5, rng)
        B = gs.RANGES["B"][0] + u[:, 0] * np.ptp(gs.RANGES["B"])
        C = gs.RANGES["C"][0] + u[:, 1] * np.ptp(gs.RANGES["C"])
        TL = gs.RANGES["T_L"][0] + u[:, 2] * np.ptp(gs.RANGES["T_L"])
        m = np.round(gs.RANGES["m"][0] + u[:, 3] * np.ptp(gs.RANGES["m"]))
        lam = lam0 + stats.norm.ppf(np.clip(u[:, 4], 1e-6, 1 - 1e-6)) * gs.LAMBDA_SD
        lam = np.clip(lam, 0.01, None)
        X = np.column_stack([B, C, TL, m, lam])

        stable_ok = lam < np.log(B) / TL
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            A = (lam + C) / (B * np.exp(-lam * TL) - 1.0)
        feas = stable_ok & np.isfinite(A) & (A > 0) & ((A + C) <= gs.MU_MAX)
        idx = np.where(feas)[0]
        print(f"\n== GP{gp:02d}  p_obs={p_obs:.4f}  lambda={lam0:.3f}  "
              f"feasible draws {feas.sum()} of {N} ==")

        target = 1.0 - (1.0 - p_obs) ** (1.0 / m[idx])
        results = {}
        for n in (300, 1200):
            g = G_vec(0.0, A[idx], C[idx], TL[idx], B[idx], n=n)
            below = p_obs < 1.0 - g ** m[idx]
            D = np.full(N, np.nan)
            D[idx] = np.where(below, solve_D_vec(target, A[idx], C[idx], TL[idx], B[idx], n=n), 1.0)
            sub, row = summarize(f"this solver, n={n}", X, D)
            results[n] = (D, sub, row, float(below.mean()))

        D_fine, sub_fine, row, share = results[300]
        rows.append(dict(gp=gp, p_obs=p_obs, lambda_donor=lam0, feasible_draws=int(feas.sum()),
                         share_below_baseline=share, **row,
                         fold_range_n1200=results[1200][2]["fold_range"]))

        if args.compare:
            start = time.time()
            D_src = np.full(N, np.nan)
            g_fail = d_fail = 0
            below_src = np.zeros(idx.size, bool)
            for q, i in enumerate(idx):
                gg = gs.G0(lam[i], B[i], C[i], TL[i])
                if not np.isfinite(gg):
                    g_fail += 1
                    D_src[i] = 1.0
                    continue
                below_src[q] = bool(p_obs < 1.0 - gg ** m[i])
                if below_src[q]:
                    D_src[i] = gs.solve_D_m(p_obs, lam[i], B[i], C[i], TL[i], m[i])
                    if not np.isfinite(D_src[i]):
                        d_fail += 1
                else:
                    D_src[i] = 1.0
            sub_src, row_src = summarize("src solver, 300 points", X, D_src)
            both = sub_src & sub_fine
            rel = np.abs(D_src[both] / D_fine[both] - 1.0)
            print(f"  src solver: baseline failed in {g_fail} draws, fit failed in {d_fail} more, "
                  f"below baseline in {100 * below_src.mean():.1f}%  ({time.time() - start:.0f} s)")
            print(f"  draws fitted by both: {both.sum()}, relative difference in D "
                  f"median {np.median(rel):.2e}, largest {rel.max():.2e}")
            rows[-1]["fold_range_src_solver"] = row_src["fold_range"]

    out = pd.DataFrame(rows)
    out.to_csv("results/global_sensitivity_fine_grid.csv", index=False, float_format="%.6g")
    print("\nfold range of fitted D across the four recipients: "
          f"{out.fold_range.min():.0f} to {out.fold_range.max():.0f}")
    print("wrote results/global_sensitivity_fine_grid.csv")


if __name__ == "__main__":
    main()
